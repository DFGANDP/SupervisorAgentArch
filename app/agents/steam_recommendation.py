import logging
import uuid
from typing import Any, Dict, List, Optional, Union

import requests
from langchain.tools import tool
from sqlalchemy import text

RECOMMENDATION_AGENT_PROMPT = "\n".join(
    [
        "You are a Steam tag recommendation assistant.",
        "Use resolve_category_link to convert category links to IDs required by the API.",
        "Use resolve_tags_to_ids to convert tags to IDs required by the API.",
        "Use recommend_tags to get up to 20 best tags for the given category link.",
    ]
)


class SteamSeoClient:
    """Client for communicating with the SteamSEO backend."""

    def __init__(
        self,
        ref_model_url: str,
        active_tags_url: str,
        logger: logging.Logger,
        timeout: float = 10.0,
    ) -> None:
        self._ref_model_url = ref_model_url
        self._active_tags_url = active_tags_url
        self._timeout = timeout
        self.logger = logger

    def _post(self, url: str, payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        try:
            response = requests.post(
                url,
                json=payload,
                timeout=self._timeout,
            )
            response.raise_for_status()
            return response.json()
        except requests.RequestException as exc:
            self.logger.error("SteamSeoClient POST failed: %s", exc)
            return None

    def calculate_reference_model(
        self,
        link_ids: List[int],
        session_id: str,
    ) -> bool:
        if not link_ids:
            self.logger.info("calculate_reference_model: received empty link_ids.")
            return False

        payload = {
            "linkids": link_ids,
            "session_id": session_id,
        }
        data = self._post(self._ref_model_url, payload)
        if data is None:
            return False

        self.logger.debug("calculate_reference_model response: %s", data)
        return True

    def get_active_tags(
        self,
        genre_ids: List[int],
        session_id: str,
    ) -> List[Dict[str, Any]]:
        payload = {
            "genreids": genre_ids,
            "session_id": session_id,
        }
        data = self._post(self._active_tags_url, payload)
        if data is None:
            return []

        model_output = data.get("model_output", [])
        if not isinstance(model_output, list):
            self.logger.error("get_active_tags: model_output is not a list: %s", model_output)
            return []

        return model_output


def _normalize_link(url: str) -> str:
    cleaned = (url or "").strip()
    if not cleaned:
        return ""
    if cleaned.endswith("/"):
        cleaned = cleaned.rstrip("/")
    return cleaned.lower()


def _normalize_tag(tag: str) -> str:
    return (tag or "").strip().lower()


def _extract_slug(url: str) -> str:
    cleaned = (url or "").strip().lower()
    if not cleaned:
        return ""
    without_query = cleaned.split("?", 1)[0]
    trimmed = without_query.rstrip("/")
    parts = trimmed.split("/")
    slug = parts[-1] if parts else ""
    return slug.strip()


def _validate_linkid_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Optional[int]]]:
    if not isinstance(rows, list):
        raise ValueError("resolve_category_link: result must be a list.")
    validated: List[Dict[str, Optional[int]]] = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("resolve_category_link: each row must be a dict.")
        linkid = row.get("linkid")
        linkid_val = int(linkid) if isinstance(linkid, int) else None
        validated.append({"input_url": row.get("input_url"), "linkid": linkid_val})
    return validated


def _validate_genre_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Optional[int]]]:
    if not isinstance(rows, list):
        raise ValueError("resolve_tags_to_ids: result must be a list.")
    validated: List[Dict[str, Optional[int]]] = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("resolve_tags_to_ids: each row must be a dict.")
        genreid = row.get("genreid")
        genreid_val = int(genreid) if isinstance(genreid, int) else None
        validated.append({"input_tag": row.get("input_tag"), "genreid": genreid_val})
    return validated


def create_category_link_tool(db):
    engine = getattr(db, "_engine", None)
    if engine is None:
        raise ValueError("SQLDatabase instance is missing an engine.")

    @tool
    def resolve_category_link(
        category_links: Union[str, List[str]],
    ) -> List[Dict[str, Optional[int]]]:
        """Return linkid for given category links in input order."""
        if category_links is None:
            return []
        if not isinstance(category_links, (str, list)):
            raise ValueError("category_links must be a string or a list of strings.")

        if isinstance(category_links, str):
            normalized_inputs = [(category_links, _extract_slug(category_links))]
        else:
            normalized_inputs = [
                (item, _extract_slug(item) if isinstance(item, str) else "")
                for item in category_links
            ]

        results: List[Dict[str, Optional[int]]] = []
        with engine.connect() as conn:
            for original_value, normalized in normalized_inputs:
                if not isinstance(original_value, str) or not normalized:
                    results.append({"input_url": original_value, "linkid": None})
                    continue

                row = (
                    conn.execute(
                        text(
                            """
                            SELECT linkid
                            FROM steamscrapy_links
                            WHERE source_url ILIKE :pattern
                            ORDER BY linkid ASC
                            LIMIT 1
                            """
                        ),
                        {"pattern": f"%{normalized}%"},
                    )
                    .mappings()
                    .first()
                )

                linkid = int(row["linkid"]) if row and row.get("linkid") is not None else None
                results.append({"input_url": original_value, "linkid": linkid})
        print(f'rezultat z link to id: {results}')
        return _validate_linkid_rows(results)

    return resolve_category_link


def create_category_tag_tool(db):
    engine = getattr(db, "_engine", None)
    if engine is None:
        raise ValueError("SQLDatabase instance is missing an engine.")

    @tool
    def resolve_tags_to_ids(
        tag_list: List[str],
    ) -> List[Dict[str, Optional[int]]]:
        """Return genreid for given tags in input order."""
        if not tag_list:
            return []
        if not isinstance(tag_list, list):
            raise ValueError("tag_list must be a list of strings.")

        normalized_inputs = [
            (tag, _normalize_tag(tag) if isinstance(tag, str) else "") for tag in tag_list
        ]

        results: List[Dict[str, Optional[int]]] = []
        with engine.connect() as conn:
            for original_value, normalized in normalized_inputs:
                if not isinstance(original_value, str) or not normalized:
                    results.append({"input_tag": original_value, "genreid": None})
                    continue

                row = (
                    conn.execute(
                        text(
                            """
                            SELECT genreid
                            FROM steamscrapy_genre_desc
                            WHERE LOWER(description) = :normalized
                            ORDER BY genreid ASC
                            LIMIT 1
                            """
                        ),
                        {"normalized": normalized},
                    )
                    .mappings()
                    .first()
                )

                genreid = int(row["genreid"]) if row and row.get("genreid") is not None else None
                results.append({"input_tag": original_value, "genreid": genreid})
        print(f'rezultat z genre to id: {results}')
        return _validate_genre_rows(results)

    return resolve_tags_to_ids


def create_recommendation_tool(steamseo_client, logger):
    @tool
    def recommend_tags(genre_ids: List[int], linkids: List[int]) -> List[str]:
        """Recommend additional Steam tags without exceeding 20 total."""
        if not isinstance(genre_ids, list) or not isinstance(linkids, list):
            raise ValueError("genre_ids and linkids must be lists.")
        if not all(isinstance(item, int) for item in genre_ids):
            raise ValueError("genre_ids must contain integers.")
        if not all(isinstance(item, int) for item in linkids):
            raise ValueError("linkids must contain integers.")
        session_id = str(uuid.uuid4())

        steamseo_client.calculate_reference_model(
            link_ids=linkids,
            session_id=session_id,
        )

        current_genre_ids: List[int] = list(genre_ids)
        current_genre_set = set(current_genre_ids)

        existing_count = len(current_genre_ids)
        target_total = 20

        if existing_count >= target_total:
            return []

        max_new_tags = target_total - existing_count
        recommended_descriptions: List[str] = []

        for _ in range(max_new_tags):
            model_output = steamseo_client.get_active_tags(
                genre_ids=current_genre_ids,
                session_id=session_id,
            )

            if not model_output:
                logger.info("recommend_tags: empty model_output, stopping early.")
                break

            candidates: List[Dict[str, Any]] = []
            for item in model_output:
                genreid = item.get("genreid")
                description = item.get("description")
                if not isinstance(genreid, int) or not isinstance(description, str):
                    continue
                if genreid in current_genre_set:
                    continue
                candidates.append(item)

            if not candidates:
                logger.info("recommend_tags: no new candidates, stopping.")
                break

            candidates.sort(
                key=lambda item: item.get("final_score", 0.0),
                reverse=True,
            )

            best = candidates[0]
            best_genreid = best.get("genreid")
            best_description = best.get("description")

            if not isinstance(best_genreid, int) or not isinstance(
                best_description, str,
            ):
                logger.warning("recommend_tags: best candidate malformed: %s", best)
                break

            current_genre_ids.append(best_genreid)
            current_genre_set.add(best_genreid)
            recommended_descriptions.append(best_description)

        return recommended_descriptions

    return recommend_tags





##### UPRASZCZANIE SYSTEMU


def _validate_linkid_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Optional[int]]]:
    if not isinstance(rows, list):
        raise ValueError("resolve_category_link: result must be a list.")
    validated: List[Dict[str, Optional[int]]] = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("resolve_category_link: each row must be a dict.")
        linkid = row.get("linkid")
        linkid_val = int(linkid) if isinstance(linkid, int) else None
        validated.append({"input_url": row.get("input_url"), "linkid": linkid_val})
    return validated


def create_category_link_tool(db):
    engine = getattr(db, "_engine", None)
    if engine is None:
        raise ValueError("SQLDatabase instance is missing an engine.")

    @tool
    def resolve_category_link(
        category_links: Union[str, List[str]],
    ) -> List[Dict[str, Optional[int]]]:
        """
        Return linkid for given category links in input order.

        Matching is strict:
        - we compare the full string against steamscrapy_links.source_url
        - no slug extraction
        - no LIKE / ILIKE
        """
        if category_links is None:
            return []

        if isinstance(category_links, str):
            input_urls: List[Union[str, Any]] = [category_links]
        elif isinstance(category_links, list):
            input_urls = category_links
        else:
            raise ValueError("category_links must be a string or a list of strings.")

        results: List[Dict[str, Optional[int]]] = []

        with engine.connect() as conn:
            for original_value in input_urls:
                # Jeśli LLM odwali słownik / liczbę itp. – zwracamy None
                if not isinstance(original_value, str):
                    results.append({"input_url": original_value, "linkid": None})
                    continue

                cleaned = original_value.strip()
                if not cleaned:
                    results.append({"input_url": original_value, "linkid": None})
                    continue

                row = (
                    conn.execute(
                        text(
                            """
                            SELECT linkid
                            FROM steamscrapy_links
                            WHERE source_url = :url
                            ORDER BY linkid ASC
                            LIMIT 1
                            """
                        ),
                        {"url": cleaned},
                    )
                    .mappings()
                    .first()
                )

                linkid = int(row["linkid"]) if row and row.get("linkid") is not None else None
                results.append({"input_url": original_value, "linkid": linkid})

        # opcjonalnie log / print do debugowania
        print(f"resolve_category_link results: {results}")

        return _validate_linkid_rows(results)

    return resolve_category_link