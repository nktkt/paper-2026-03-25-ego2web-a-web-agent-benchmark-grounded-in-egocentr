"""Task categories and website pool for Ego2Web.

From Section 3.2 and Figure 4 of the paper.
"""

from __future__ import annotations

from enum import Enum


class TaskCategory(str, Enum):
    """Task categories from Figure 4(a)."""

    E_COMMERCE = "e_commerce"
    MEDIA_RETRIEVAL = "media_retrieval"
    KNOWLEDGE_LOOKUP = "knowledge_lookup"
    LOCAL_MAPS = "local_maps"
    OTHERS = "others"


# Distribution from Figure 4(a)
CATEGORY_DISTRIBUTION: dict[TaskCategory, float] = {
    TaskCategory.E_COMMERCE: 0.503,
    TaskCategory.MEDIA_RETRIEVAL: 0.241,
    TaskCategory.KNOWLEDGE_LOOKUP: 0.170,
    TaskCategory.LOCAL_MAPS: 0.060,
    TaskCategory.OTHERS: 0.026,
}

CATEGORY_LABELS: dict[TaskCategory, str] = {
    TaskCategory.E_COMMERCE: "E-Commerce",
    TaskCategory.MEDIA_RETRIEVAL: "Media Retrieval",
    TaskCategory.KNOWLEDGE_LOOKUP: "Knowledge Lookup",
    TaskCategory.LOCAL_MAPS: "Local / Maps",
    TaskCategory.OTHERS: "Others",
}

# Website pool from Figure 4(b) and Section 3.2
WEBSITE_POOL: dict[str, list[str]] = {
    "e_commerce": ["amazon.com", "ebay.com", "walmart.com", "target.com", "etsy.com",
                    "bestbuy.com", "nike.com", "ikea.com"],
    "media_retrieval": ["youtube.com", "reddit.com", "imdb.com"],
    "knowledge_lookup": ["wikipedia.org", "stackexchange.com"],
    "local_maps": ["google.com/maps", "tripadvisor.com", "yelp.com"],
    "others": [],
}

# All websites as flat list
ALL_WEBSITES: list[str] = [w for sites in WEBSITE_POOL.values() for w in sites]


def get_websites_for_category(category: TaskCategory) -> list[str]:
    """Get the website pool for a given task category."""
    return WEBSITE_POOL.get(category.value, [])


def infer_category_from_website(website: str) -> TaskCategory | None:
    """Infer the task category from a website domain."""
    domain = website.lower().replace("https://", "").replace("http://", "").replace("www.", "")
    for cat_key, sites in WEBSITE_POOL.items():
        for site in sites:
            if domain.startswith(site) or site.startswith(domain):
                return TaskCategory(cat_key)
    return None
