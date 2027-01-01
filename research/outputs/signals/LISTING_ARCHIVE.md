# A free source of real listings: estate agents' own pages in a public web archive

Many agents name a page after the home (`/property/12-high-street-ab1-2cd/`). Common Crawl's public index lists every page it saw, and when. So the index alone,
without opening a page, says that this agent had this home on its site that day. `listing_archive_index.py` reads the UK part of each crawl,
`listing_archive.py` matches the pages to homes in the sale records, and `listing_archive_test.py` asks what became of them.

It covers July 2021 to August 2022 and December 2023 to December 2026: 88,436 sightings of 41,746 homes. Property portals are left out.

**Corrected on 1 January 2027.** Reading the first 1,000 pages showed a fault in the matching: a town was taken as named when the word came from the street or from
"for sale", so 65 High Street in Tranent, Scotland, counted as 65 High Street in Street, Somerset. About 2% of pages were wrong, but 46% of the pages of homes that
seemed to be with two agents. The town must now be named apart from the street, and each page's own postcode is checked. Every figure below is on the corrected matching.

## It is real, and it fades

Homes on an agent's site at least six months after the owner bought, and not sold since. The page appeared after the archive already knew the site,
so it is not an old page left up. Scoring days are each 1 January and 1 July.

| Last seen for sale | Homes counted | Sold within 6 months | All homes | Within 12 months | All homes |
|---|---|---|---|---|---|
| 0 to 2 months ago | 15,518 | 12.9% | 1.7% | 17.9% | 3.5% |
| 3 to 5 months ago | 18,359 | 10.9% | 1.8% | 14.8% | 3.6% |
| 6 to 11 months ago | 17,253 | 5.8% | 1.8% | 9.6% | 3.4% |
| 12 to 17 months ago | 10,093 | 3.9% | 1.6% | 6.6% | 3.2% |
| 18 to 23 months ago | 6,818 | 3.0% | 1.7% | 4.6% | 3.2% |
| 24 to 35 months ago | 6,602 | 2.4% | 1.7% | 4.6% | 3.5% |
| 36 to 95 months ago | 4,940 | 1.8% | 1.8% | 3.3% | 3.6% |

## Agents, auctions and a change of agent

| Homes | Counted | Sold within 6 months | Within 12 months |
|---|---|---|---|
| seen under 6 months ago: one site, an agent | 21,302 | 13.0% | 18.0% |
| seen under 6 months ago: one site, an auction house | 9,493 | 3.4% | 5.8% |
| seen under 6 months ago: two or more sites | 415 | 3.9% | 3.6% |
| seen 6 to 23 months ago: one site, an agent | 25,992 | 4.5% | 7.0% |
| seen 6 to 23 months ago: one site, an auction house | 8,668 | 2.2% | 4.2% |
| seen 6 to 23 months ago: two or more sites | 273 | 3.7% | 5.3% |

Homes seen on two or more sites did not sell faster, but there are too few of them, and too many are investors' homes and auction lots, to settle the point.
Auction houses keep pages of past lots up, sold or not, which is why theirs say little.

A closer look (`listing_agent_change.py`): homes seen with one agent, then later only with another, against homes seen as long with one agent, the last
sighting in the same half-year. Too few to settle it. Within 6 months of the last sighting 8.1% of 62 that moved had sold against 16.1% of like homes
(gap -15 to 0 points); within 12 months 14.6% of 48 against 19.2% (-15 to +7).

Price cuts need the pages themselves. `listing_archive_pages.py` reads them, `listing_archive_facts.py` finds the asking price and status, and
`listing_price_cut_test.py` is the test, written before any page was read. On 60 trial pages the price beside the address matched the one given to search
engines each time both were there (5), and on the first 951 pages read for the test again each time (102). Reading goes on from 1 January 2027.

## Why it is not in the live score

- **No sign that it adds to the score.** Among homes last seen 12 to 23 months before the day, 3.6% sold 6 to 18 months on; the score with the
  certificate step had said 3.8% (754 homes, a tenth of postcode districts, so a small difference could be missed).
- **It sees too little.** 0.4% of the homes sold in 2025 had been seen on an agent's site in the nine months before. Today it would touch about 12,000 homes of 15.9 million, those last seen 3 to 35 months ago.
- It sees neither prices nor whether a home was withdrawn. The pages themselves would, but only for these same few homes.

## Rights

The index is read for research. Common Crawl's terms leave each site's rights with that site, bar sending unsolicited mail with the service, and advise legal
advice before commercial use. As nothing from it reaches the live score, the site and any mailing do not depend on it.
