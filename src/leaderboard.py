import requests
from typing import Optional, Dict, Iterable


class OpenSkyLeaderboard:
    def __init__(
        self,
        competition_id: str = "71c49292-6139-425f-803a-52ee8730ba58",
        base_url: str = "https://datacomp.opensky-network.org",
        limit: int = 200,
        timeout: int = 20,
    ):
        self.base_url = base_url.rstrip("/")
        self.competition_id = competition_id
        self.limit = limit
        self.timeout = timeout
        self._endpoint = (
            f"{self.base_url}/api/competitions/{self.competition_id}/leaderboard"
        )

    def _fetch_page(self, cursor: Optional[str] = None) -> Dict:
        params = {"limit": self.limit}
        if cursor:
            params["cursor"] = cursor

        resp = requests.get(self._endpoint, params=params, timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()

    def _iter_leaderboard(self):
        cursor = None
        while True:
            page = self._fetch_page(cursor)
            for item in page.get("items", []):
                yield item
            cursor = page.get("nextCursor")
            if not cursor:
                break

    def get_team_all_entries(self, team_name: str) -> Iterable[Dict]:
        entries = []
        for item in self._iter_leaderboard():
            if item.get("teamName") == team_name:
                entries.append(item)
        return entries

    def get_team_best_entry(self, team_name: str) -> Optional[Dict]:
        """
        Select the team's best entry by *lowest score*,
        not by global leaderboard order.
        """
        entries = list(self.get_team_all_entries(team_name))
        if not entries:
            return None

        # Sort: lowest score is best
        entries_sorted = sorted(entries, key=lambda x: x.get("score", float("inf")))

        # Best entry is first
        best = entries_sorted[0]

        # Rank within team (1-based index among sorted team entries)
        team_rank = entries_sorted.index(best) + 1

        return {
            "teamName": best.get("teamName"),
            "score": best.get("score"),
            "rank_within_team": team_rank,
            "filename": best.get("filename"),
            "submissionId": best.get("submissionId"),
            "usedPairs": best.get("usedPairs"),
            "processedAt": best.get("processedAt"),
        }

    def get_team_score_and_rank(self, team_name: str) -> Optional[Dict]:
        best = self.get_team_best_entry(team_name)
        if not best:
            return None
        return {
            "teamName": best["teamName"],
            "score": best["score"],
            "rank_within_team": best["rank_within_team"],
        }


if __name__ == "__main__":
    client = OpenSkyLeaderboard()
    team = "confident-hedgehog"

    # Best-ranked entry (current best score)
    info = client.get_team_score_and_rank(team)
    if info:
        print(f"Team: {info['teamName']}, Score: {info['score']}")
    else:
        print("Team not found on the leaderboard.")

    print("Team's best entry:")
    best_row = client.get_team_best_entry(team)
    print(best_row)

    # print("All submissions:")
    # all_rows = client.get_team_all_entries(team)
    # for r in all_rows:
    #     print(r)
