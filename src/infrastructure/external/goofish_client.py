import hashlib
import json
import time
from dataclasses import dataclass
from typing import Any, Optional
from urllib.parse import urlencode

import httpx

APP_KEY = "34839810"
JSV = "2.7.2"
API_VERSION = "1.0"
BASE_URL = "https://h5api.m.goofish.com/h5"
DEFAULT_TIMEOUT_SECONDS = 20.0
DEFAULT_SEARCH_PAGE_SIZE = 30
DEFAULT_USER_ITEMS_PAGE_SIZE = 20
DEFAULT_USER_RATINGS_PAGE_SIZE = 20


class GoofishApiError(Exception):
    """Base exception for Goofish API failures."""


class GoofishLoginRequiredError(GoofishApiError):
    """Raised when the saved login state/cookies are no longer valid."""


class GoofishRiskControlError(GoofishApiError):
    """Raised when Goofish risk-control or verification blocks the request."""


@dataclass(frozen=True)
class RegionSelection:
    province: Optional[str] = None
    city: Optional[str] = None
    area: Optional[str] = None
    extra_division: str = ""


def load_state_snapshot(state_file: str) -> Any:
    with open(state_file, "r", encoding="utf-8") as fh:
        return json.load(fh)


def extract_cookies(snapshot: Any) -> list[dict[str, Any]]:
    if isinstance(snapshot, list):
        return [cookie for cookie in snapshot if isinstance(cookie, dict)]
    if isinstance(snapshot, dict):
        cookies = snapshot.get("cookies")
        if isinstance(cookies, list):
            return [cookie for cookie in cookies if isinstance(cookie, dict)]
        storage = snapshot.get("storage") or {}
        storage_cookies = storage.get("cookies")
        if isinstance(storage_cookies, list):
            return [cookie for cookie in storage_cookies if isinstance(cookie, dict)]
    return []


def extract_headers(snapshot: Any) -> dict[str, str]:
    if isinstance(snapshot, dict):
        headers = snapshot.get("headers")
        if isinstance(headers, dict):
            return {
                str(key): str(value)
                for key, value in headers.items()
                if key and value is not None
            }
    return {}


def build_region_selection(region: str) -> Optional[RegionSelection]:
    raw_parts = [part.strip() for part in str(region or "").split("/") if part.strip()]
    if not raw_parts:
        return None

    province = raw_parts[0]
    if province == "全国":
        extra_division = raw_parts[1] if len(raw_parts) >= 2 else ""
        return RegionSelection(extra_division=extra_division)

    city = raw_parts[1] if len(raw_parts) >= 2 else None
    area = raw_parts[2] if len(raw_parts) >= 3 else None

    if city and city.startswith("全"):
        city = None
    if area and area.startswith("全"):
        area = None

    return RegionSelection(province=province, city=city, area=area)


def build_region_extra_filter(region: str) -> str:
    selection = build_region_selection(region)
    if not selection:
        return "{}"

    division_list: list[dict[str, str]] = []
    if selection.province:
        division = {"province": selection.province}
        if selection.city:
            division["city"] = selection.city
        if selection.area:
            division["area"] = selection.area
        division_list.append(division)

    payload = {
        "divisionList": division_list,
        "excludeMultiPlacesSellers": "0",
        "extraDivision": selection.extra_division,
    }
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def build_search_payload(
    *,
    keyword: str,
    page_number: int,
    rows_per_page: int = DEFAULT_SEARCH_PAGE_SIZE,
    personal_only: bool = False,
    free_shipping: bool = False,
    new_publish_option: str = "",
    min_price: Optional[str] = None,
    max_price: Optional[str] = None,
    region: str = "",
) -> dict[str, Any]:
    quick_filters: list[str] = []
    if personal_only:
        quick_filters.append("filterPersonal")
    if free_shipping:
        quick_filters.append("filterFreePostage")

    search_filters: list[str] = []

    publish_option = (new_publish_option or "").strip()
    sort_field = ""
    sort_value = ""
    if publish_option == "最新":
        sort_field = "create"
        sort_value = "desc"
    elif publish_option in {"1天内", "3天内", "7天内", "14天内"}:
        days = publish_option.replace("天内", "")
        search_filters.append(f"publishDays:{days};")

    min_price_value = str(min_price).strip() if min_price is not None else ""
    max_price_value = str(max_price).strip() if max_price is not None else ""
    if min_price_value or max_price_value:
        lower = min_price_value or "undefined"
        upper = max_price_value or "undefined"
        search_filters.append(f"priceRange:{lower},{upper};")

    if quick_filters:
        search_filters.append(f"quickFilter:{','.join(quick_filters)};")

    if search_filters or sort_field or sort_value or publish_option == "最新":
        prop_value_str: dict[str, Any] = {"searchFilter": "".join(search_filters)}
    else:
        prop_value_str = {}

    return {
        "pageNumber": page_number,
        "keyword": keyword,
        "fromFilter": bool(prop_value_str),
        "rowsPerPage": rows_per_page,
        "sortValue": sort_value,
        "sortField": sort_field,
        "customDistance": "",
        "gps": "",
        "propValueStr": prop_value_str,
        "customGps": "",
        "searchReqFromPage": "pcSearch",
        "extraFilterValue": build_region_extra_filter(region),
        "userPositionJson": "{}",
    }


class GoofishMtopClient:
    def __init__(
        self,
        *,
        snapshot: Any,
        proxy: Optional[str] = None,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
    ) -> None:
        self.snapshot = snapshot
        self.proxy = proxy
        self.timeout = timeout
        self._client: Optional[httpx.AsyncClient] = None
        self._default_headers = self._build_default_headers()

    @classmethod
    def from_state_file(
        cls,
        state_file: str,
        *,
        snapshot_data: Any = None,
        proxy: Optional[str] = None,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
    ) -> "GoofishMtopClient":
        snapshot = snapshot_data if snapshot_data is not None else load_state_snapshot(state_file)
        return cls(snapshot=snapshot, proxy=proxy, timeout=timeout)

    async def __aenter__(self) -> "GoofishMtopClient":
        self._client = httpx.AsyncClient(
            headers=self._default_headers,
            cookies=self._build_cookie_jar(),
            timeout=self.timeout,
            proxy=self.proxy,
            follow_redirects=True,
            http2=False,
        )
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def search_items(
        self,
        *,
        keyword: str,
        page_number: int,
        rows_per_page: int = DEFAULT_SEARCH_PAGE_SIZE,
        personal_only: bool = False,
        free_shipping: bool = False,
        new_publish_option: str = "",
        min_price: Optional[str] = None,
        max_price: Optional[str] = None,
        region: str = "",
    ) -> dict[str, Any]:
        payload = build_search_payload(
            keyword=keyword,
            page_number=page_number,
            rows_per_page=rows_per_page,
            personal_only=personal_only,
            free_shipping=free_shipping,
            new_publish_option=new_publish_option,
            min_price=min_price,
            max_price=max_price,
            region=region,
        )
        search_keyword = urlencode({"q": keyword})
        referer = f"https://www.goofish.com/search?{search_keyword}"
        return await self._call_api(
            "mtop.taobao.idlemtopsearch.pc.search",
            payload,
            referer=referer,
        )

    async def get_item_detail(self, item_id: str | int) -> dict[str, Any]:
        normalized_item_id = str(item_id).strip()
        return await self._call_api(
            "mtop.taobao.idle.pc.detail",
            {"itemId": normalized_item_id},
            referer=f"https://www.goofish.com/item?id={normalized_item_id}",
        )

    async def get_user_page_head(self, user_id: str | int) -> dict[str, Any]:
        normalized_user_id = str(user_id).strip()
        return await self._call_api(
            "mtop.idle.web.user.page.head",
            {"self": False, "userId": normalized_user_id},
            referer=f"https://www.goofish.com/personal?userId={normalized_user_id}",
        )

    async def get_user_items(
        self,
        user_id: str | int,
        *,
        page_number: int = 1,
        page_size: int = DEFAULT_USER_ITEMS_PAGE_SIZE,
    ) -> dict[str, Any]:
        normalized_user_id = str(user_id).strip()
        return await self._call_api(
            "mtop.idle.web.xyh.item.list",
            {
                "needGroupInfo": True,
                "pageNumber": page_number,
                "userId": normalized_user_id,
                "pageSize": page_size,
            },
            referer=f"https://www.goofish.com/personal?userId={normalized_user_id}",
        )

    async def get_user_ratings(
        self,
        user_id: str | int,
        *,
        page_number: int = 1,
        rows_per_page: int = DEFAULT_USER_RATINGS_PAGE_SIZE,
    ) -> dict[str, Any]:
        normalized_user_id = str(user_id).strip()
        return await self._call_api(
            "mtop.idle.web.trade.rate.list",
            {
                "rateType": 0,
                "ratedUid": normalized_user_id,
                "raterType": 0,
                "rowsPerPage": rows_per_page,
                "pageNumber": page_number,
                "foldFlag": 0,
                "fishAdCode": "330110",
                "extraTag": "",
            },
            referer=f"https://www.goofish.com/personal?userId={normalized_user_id}",
        )

    @staticmethod
    def search_has_next_page(response_json: dict[str, Any]) -> bool:
        data = response_json.get("data") or {}
        result_info = data.get("resultInfo") or {}
        control_fields = result_info.get("searchResControlFields") or {}
        if isinstance(control_fields.get("nextPage"), bool):
            return control_fields["nextPage"]
        return bool(result_info.get("hasNextPage"))

    @staticmethod
    def user_items_has_next_page(response_json: dict[str, Any]) -> bool:
        return bool((response_json.get("data") or {}).get("nextPage"))

    @staticmethod
    def user_ratings_has_next_page(response_json: dict[str, Any]) -> bool:
        return bool((response_json.get("data") or {}).get("nextPage"))

    def _build_default_headers(self) -> dict[str, str]:
        snapshot_headers = extract_headers(self.snapshot)
        headers: dict[str, str] = {}
        for key, value in snapshot_headers.items():
            lowered = key.lower()
            if lowered in {"cookie", "content-length", "host"}:
                continue
            headers[key] = value

        headers.setdefault(
            "User-Agent",
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/146.0.0.0 Safari/537.36",
        )
        headers.setdefault("Accept", "application/json, text/plain, */*")
        headers.setdefault("Accept-Language", "zh-CN,zh;q=0.9")
        headers["Origin"] = "https://www.goofish.com"
        headers["Content-Type"] = "application/x-www-form-urlencoded"
        return headers

    def _build_cookie_jar(self) -> httpx.Cookies:
        jar = httpx.Cookies()
        for cookie in extract_cookies(self.snapshot):
            name = cookie.get("name")
            value = cookie.get("value")
            if not name or value is None:
                continue
            domain = cookie.get("domain")
            path = cookie.get("path") or "/"
            if domain:
                jar.set(name, value, domain=domain, path=path)
            else:
                jar.set(name, value, path=path)
        return jar

    def _get_token(self) -> str:
        if self._client is None:
            raise GoofishApiError("HTTP client not initialized")
        raw_token = self._client.cookies.get("_m_h5_tk")
        if not raw_token:
            raise GoofishLoginRequiredError("登录态中缺少 _m_h5_tk，可能已失效。")
        token = str(raw_token).split("_", 1)[0].strip()
        if not token:
            raise GoofishLoginRequiredError("登录态中的 _m_h5_tk 无效，可能已失效。")
        return token

    def _build_request_url(self, api: str, data_str: str) -> str:
        token = self._get_token()
        timestamp = str(int(time.time() * 1000))
        sign = hashlib.md5(f"{token}&{timestamp}&{APP_KEY}&{data_str}".encode("utf-8")).hexdigest()
        params = {
            "jsv": JSV,
            "appKey": APP_KEY,
            "t": timestamp,
            "sign": sign,
            "v": API_VERSION,
            "type": "originaljson",
            "accountSite": "xianyu",
            "dataType": "json",
            "timeout": str(int(self.timeout * 1000)),
            "api": api,
            "sessionOption": "AutoLoginOnly",
        }
        return f"{BASE_URL}/{api}/{API_VERSION}/?{urlencode(params)}"

    async def _call_api(
        self,
        api: str,
        payload: dict[str, Any],
        *,
        referer: str,
    ) -> dict[str, Any]:
        if self._client is None:
            raise GoofishApiError("HTTP client not initialized")

        data_str = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        last_error: Optional[Exception] = None

        for attempt in range(2):
            url = self._build_request_url(api, data_str)
            response = await self._client.post(
                url,
                headers={"Referer": referer},
                data={"data": data_str},
            )
            response.raise_for_status()
            try:
                body = response.json()
            except json.JSONDecodeError as exc:
                raise GoofishApiError(f"接口 {api} 返回了无法解析的 JSON。") from exc

            ret = [str(item) for item in (body.get("ret") or [])]
            ret_text = " | ".join(ret)

            if self._is_success(ret):
                return body

            if self._is_risk_control(ret_text):
                raise GoofishRiskControlError(ret_text or f"接口 {api} 触发风控。")

            if self._is_login_required(ret_text):
                raise GoofishLoginRequiredError(ret_text or f"接口 {api} 提示需要重新登录。")

            if self._should_retry_for_token(ret_text) and attempt == 0:
                last_error = GoofishApiError(ret_text)
                continue

            raise GoofishApiError(ret_text or f"接口 {api} 调用失败。")

        if last_error is not None:
            raise last_error
        raise GoofishApiError(f"接口 {api} 调用失败。")

    @staticmethod
    def _is_success(ret: list[str]) -> bool:
        return any(item.startswith("SUCCESS") for item in ret)

    @staticmethod
    def _should_retry_for_token(ret_text: str) -> bool:
        return any(
            marker in ret_text
            for marker in (
                "FAIL_SYS_TOKEN_EXOIRED",
                "FAIL_SYS_ILLEGAL_ACCESS",
                "令牌过期",
            )
        )

    @staticmethod
    def _is_login_required(ret_text: str) -> bool:
        return any(
            marker in ret_text
            for marker in (
                "FAIL_SYS_SESSION_EXPIRED",
                "FAIL_SYS_USER_NOT_LOGIN",
                "SESSION_EXPIRED",
                "需要登录",
                "重新登录",
            )
        )

    @staticmethod
    def _is_risk_control(ret_text: str) -> bool:
        return any(
            marker in ret_text
            for marker in (
                "FAIL_SYS_USER_VALIDATE",
                "RGV587_ERROR",
                "验证",
                "风控",
            )
        )
