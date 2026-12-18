"""监管原文清单。只收录已经落到 data/reg/raw 的页面。"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "reg" / "raw"

# 短链 /basel_framework/chapter/CRE/20.htm 会 302 到框架壳页面，正文不在 HTML 里。
# 下面用 BIS 自己给出的 inforce/published 版本页，段落 id 可以锚回去。
SOURCES: list[dict] = [
    {
        "id": "cre20",
        "file": "cre20.html",
        "regulator": "BIS",
        "family": "credit_sa",
        "inforce": "2026-11-30",
        "published": "2026-11-30",
        "title": "CRE20 Standardised approach: individual exposures",
        "url": "https://www.bis.org/committees/bcbs/basel-framework/standard/cre/20/inforce/2026-11-30/published/2026-11-30",
    },
    {
        "id": "cre32_2023",
        "file": "cre32_2023.html",
        "regulator": "BIS",
        "family": "credit_irb",
        "inforce": "2023-01-01",
        "published": "2020-03-27",
        "title": "CRE32 IRB approach: risk components",
        "url": "https://www.bis.org/committees/bcbs/basel-framework/standard/cre/32/inforce/2023-01-01/published/2020-03-27",
    },
    {
        "id": "cre32_2028",
        "file": "cre32_ver.html",
        "regulator": "BIS",
        "family": "credit_irb",
        "inforce": "2028-11-01",
        "published": "2025-10-28",
        "title": "CRE32 IRB approach: risk components",
        "url": "https://www.bis.org/committees/bcbs/basel-framework/standard/cre/32/inforce/2028-11-01/published/2025-10-28",
    },
    {
        "id": "cre50",
        "file": "cre50.html",
        "regulator": "BIS",
        "family": "credit_ccr",
        "inforce": "2019-12-15",
        "published": "2024-07-05",
        "title": "CRE50 Counterparty credit risk definitions and terminology",
        "url": "https://www.bis.org/committees/bcbs/basel-framework/standard/cre/50/inforce/2019-12-15/published/2024-07-05",
    },
    {
        "id": "mar11",
        "file": "mar11.html",
        "regulator": "BIS",
        "family": "market_framework",
        "inforce": "2023-01-01",
        "published": "2020-03-27",
        "title": "MAR11 Definitions and application of market risk",
        "url": "https://www.bis.org/committees/bcbs/basel-framework/standard/mar/11/inforce/2023-01-01/published/2020-03-27",
    },
    {
        "id": "mar20",
        "file": "mar20.html",
        "regulator": "BIS",
        "family": "market_sa",
        "inforce": "2023-01-01",
        "published": "2020-03-27",
        "title": "MAR20 Standardised approach: general provisions and structure",
        "url": "https://www.bis.org/committees/bcbs/basel-framework/standard/mar/20/inforce/2023-01-01/published/2020-03-27",
    },
    {
        "id": "mar21",
        "file": "mar21.html",
        "regulator": "BIS",
        "family": "market_sa",
        "inforce": "2023-01-01",
        "published": "2026-03-23",
        "title": "MAR21 Standardised approach: sensitivities-based method",
        "url": "https://www.bis.org/committees/bcbs/basel-framework/standard/mar/21/inforce/2023-01-01/published/2026-03-23",
    },
    {
        "id": "mar22",
        "file": "mar22.html",
        "regulator": "BIS",
        "family": "market_sa",
        "inforce": "2023-01-01",
        "published": "2020-03-27",
        "title": "MAR22 Standardised approach: default risk capital requirement",
        "url": "https://www.bis.org/committees/bcbs/basel-framework/standard/mar/22/inforce/2023-01-01/published/2020-03-27",
    },
    {
        "id": "mar23",
        "file": "mar23.html",
        "regulator": "BIS",
        "family": "market_sa",
        "inforce": "2023-01-01",
        "published": "2020-03-27",
        "title": "MAR23 Standardised approach: residual risk add-on",
        "url": "https://www.bis.org/committees/bcbs/basel-framework/standard/mar/23/inforce/2023-01-01/published/2020-03-27",
    },
    {
        "id": "mar30",
        "file": "mar30.html",
        "regulator": "BIS",
        "family": "market_ima",
        "inforce": "2023-01-01",
        "published": "2024-07-05",
        "title": "MAR30 Internal models approach: general provisions",
        "url": "https://www.bis.org/committees/bcbs/basel-framework/standard/mar/30/inforce/2023-01-01/published/2024-07-05",
    },
    {
        "id": "mar33",
        "file": "mar33.html",
        "regulator": "BIS",
        "family": "market_ima",
        "inforce": "2023-01-01",
        "published": "2020-06-05",
        "title": "MAR33 Internal models approach: capital requirements calculation",
        "url": "https://www.bis.org/committees/bcbs/basel-framework/standard/mar/33/inforce/2023-01-01/published/2020-06-05",
    },
    {
        "id": "d457",
        "file": "d457.html",
        "regulator": "BIS",
        "family": "frtb_publication",
        "inforce": "2022-01-01",
        "published": "2019-01-14",
        "title": "Minimum capital requirements for market risk (d457)",
        "url": "https://www.bis.org/bcbs/publ/d457.htm",
    },
    {
        "id": "osfi_car4",
        "file": "osfi4.html",
        "regulator": "OSFI",
        "family": "credit_sa",
        "inforce": "2026-01-01",
        "published": "2026-01-01",
        "title": "OSFI CAR 2026 Chapter 4 Credit Risk – Standardized Approach",
        "url": "https://www.osfi-bsif.gc.ca/en/guidance/guidance-library/capital-adequacy-requirements-car-2026-chapter-4-credit-risk-standardized-approach",
    },
    {
        "id": "osfi_car5",
        "file": "osfi5.html",
        "regulator": "OSFI",
        "family": "credit_irb",
        "inforce": "2026-01-01",
        "published": "2026-01-01",
        "title": "OSFI CAR 2026 Chapter 5 Credit Risk – Internal Ratings-Based Approach",
        "url": "https://www.osfi-bsif.gc.ca/en/guidance/guidance-library/capital-adequacy-requirements-car-2026-chapter-5-credit-risk-internal-ratings-based-approach",
    },
]


def by_id(source_id: str) -> dict:
    for src in SOURCES:
        if src["id"] == source_id:
            return src
    raise KeyError(source_id)
