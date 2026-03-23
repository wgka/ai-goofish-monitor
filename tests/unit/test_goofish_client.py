from src.infrastructure.external.goofish_client import (
    build_region_extra_filter,
    build_search_payload,
)


def test_build_search_payload_base_matches_har_shape():
    payload = build_search_payload(keyword="claude api", page_number=1)

    assert payload == {
        "pageNumber": 1,
        "keyword": "claude api",
        "fromFilter": False,
        "rowsPerPage": 30,
        "sortValue": "",
        "sortField": "",
        "customDistance": "",
        "gps": "",
        "propValueStr": {},
        "customGps": "",
        "searchReqFromPage": "pcSearch",
        "extraFilterValue": "{}",
        "userPositionJson": "{}",
    }


def test_build_search_payload_latest_uses_sort_fields():
    payload = build_search_payload(
        keyword="claude api",
        page_number=1,
        new_publish_option="最新",
    )

    assert payload["fromFilter"] is True
    assert payload["sortField"] == "create"
    assert payload["sortValue"] == "desc"
    assert payload["propValueStr"] == {"searchFilter": ""}


def test_build_search_payload_combines_filters_in_browser_order():
    payload = build_search_payload(
        keyword="claude api",
        page_number=1,
        personal_only=True,
        free_shipping=True,
        new_publish_option="1天内",
        min_price="1",
        max_price="100",
    )

    assert payload["fromFilter"] is True
    assert payload["sortField"] == ""
    assert payload["sortValue"] == ""
    assert payload["propValueStr"] == {
        "searchFilter": "publishDays:1;priceRange:1,100;quickFilter:filterPersonal,filterFreePostage;"
    }


def test_build_region_extra_filter_supports_province_city_district():
    assert (
        build_region_extra_filter("河北/石家庄/长安区")
        == '{"divisionList":[{"province":"河北","city":"石家庄","area":"长安区"}],"excludeMultiPlacesSellers":"0","extraDivision":""}'
    )


def test_build_region_extra_filter_supports_citywide_and_nationwide_groups():
    assert (
        build_region_extra_filter("北京/全北京")
        == '{"divisionList":[{"province":"北京"}],"excludeMultiPlacesSellers":"0","extraDivision":""}'
    )
    assert (
        build_region_extra_filter("全国/珠三角")
        == '{"divisionList":[],"excludeMultiPlacesSellers":"0","extraDivision":"珠三角"}'
    )
