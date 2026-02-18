import pandas as pd
import numpy as np
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from .utils import normalize_colname, pick_col

class CSVBookRetriever:
    def __init__(self, csv_path: str):
        try:
            df = pd.read_csv(csv_path)
        except UnicodeDecodeError:
            df = pd.read_csv(csv_path, encoding="latin-1")

        self.col_map = {normalize_colname(c): c for c in df.columns}
        self.df = df.rename(columns={v: k for k, v in self.col_map.items()})
        self.norm_cols = list(self.df.columns)

        # Guess columns (best effort)
        self.title_col = pick_col(self.norm_cols, [r"^title$", r"title", r"book_title", r"name"])
        self.author_col = pick_col(self.norm_cols, [r"author", r"authors", r"writer"])
        self.language_col = pick_col(self.norm_cols, [r"language", r"lang"])
        self.publisher_col = pick_col(self.norm_cols, [r"publisher", r"publishing"])
        self.year_col = pick_col(self.norm_cols, [r"year", r"publication_year", r"published"])
        self.rating_col = pick_col(self.norm_cols, [r"average_rating", r"^rating$", r"rating(?!s?_count)", r"book_rating", r"book_rating"])
        self.rating_count_col = pick_col(self.norm_cols, [r"ratings?_count", r"num_ratings", r"rating_count", r"reviews?_count"])
        self.pages_col = pick_col(self.norm_cols, [r"pages", r"num_pages", r"page_count"])
        self.price_col = pick_col(self.norm_cols, [r"price", r"amount", r"mrp"])
        self.genre_col = pick_col(self.norm_cols, [r"genre", r"category", r"categories", r"tag", r"tags"])

        # Build TF-IDF searchable text
        text_cols = []
        for c in [self.title_col, self.author_col, self.language_col, self.publisher_col, self.genre_col]:
            if c and c in self.df.columns:
                text_cols.append(c)
        for c in self.norm_cols:
            if any(k in c for k in ["description", "summary", "blurb", "isbn"]):
                text_cols.append(c)

        text_cols = list(dict.fromkeys(text_cols))

        def row_text(row):
            parts = []
            for c in text_cols:
                v = row.get(c, "")
                if pd.notna(v):
                    parts.append(str(v))
            return " | ".join(parts)

        self.df["_row_text"] = self.df.apply(row_text, axis=1).fillna("")
        self.vectorizer = TfidfVectorizer(stop_words="english", max_features=60000)
        self.matrix = self.vectorizer.fit_transform(self.df["_row_text"].values)

    # ---------- helpers ----------
    def _to_num(self, series):
        return pd.to_numeric(series, errors="coerce")

    def _parse_top_n(self, q: str, default=5):
        m = re.search(r"\btop\s+(\d+)\b", q)
        return int(m.group(1)) if m else default

    def _contains_filter(self, df, col, value):
        if not col or col not in df.columns:
            return df
        return df[df[col].astype(str).str.lower().str.contains(value.lower(), na=False)]

    def _apply_year_filter(self, df, q: str):
        if not self.year_col or self.year_col not in df.columns:
            return df

        df = df.copy()
        df["_y"] = self._to_num(df[self.year_col])

        # between YYYY and YYYY
        m_between = re.search(r"between\s+(\d{4})\s+and\s+(\d{4})", q)
        if m_between:
            y1, y2 = int(m_between.group(1)), int(m_between.group(2))
            return df[(df["_y"] >= y1) & (df["_y"] <= y2)]

        # in/on YYYY (exact year)
        m_exact = re.search(r"\b(in|on|during)\s+(\d{4})\b", q)
        if m_exact:
            y = int(m_exact.group(2))
            return df[df["_y"] == y]

        # "books 2019" (year alone in query)
        m_year = re.search(r"\b(19\d{2}|20\d{2})\b", q)
        if m_year and any(w in q for w in ["book", "books", "published", "release", "released"]):
            y = int(m_year.group(1))
            return df[df["_y"] == y]

        # after/since YYYY
        m_after = re.search(r"(after|since)\s+(\d{4})", q)
        if m_after:
            y = int(m_after.group(2))
            return df[df["_y"] > y]

        # before/prior to YYYY
        m_before = re.search(r"(before|prior to)\s+(\d{4})", q)
        if m_before:
            y = int(m_before.group(2))
            return df[df["_y"] < y]

        return df

    # ⭐ upgraded sorter (works even if column names are unknown)
    def _sort_top(self, df, metric_col, n):
        # If metric column is known → use it
        if metric_col and metric_col in df.columns:
            tmp = df.copy()
            tmp["_m"] = pd.to_numeric(tmp[metric_col], errors="coerce")
            tmp = tmp.dropna(subset=["_m"]).sort_values("_m", ascending=False)
            return tmp.head(n)

        # FALLBACK: auto-detect numeric columns
        numeric_cols = []
        for c in df.columns:
            if c == "_row_text":
                continue
            nums = pd.to_numeric(df[c], errors="coerce")
            if nums.notna().sum() > max(3, len(df) * 0.3):  # >=30% numeric
                numeric_cols.append(c)

        if not numeric_cols:
            return df.head(n)

        # Prefer columns with rating-like keywords
        priority_words = ["rating", "score", "stars", "review", "votes", "count"]
        for word in priority_words:
            for c in numeric_cols:
                if word in c.lower():
                    tmp = df.copy()
                    tmp["_m"] = pd.to_numeric(tmp[c], errors="coerce")
                    tmp = tmp.dropna(subset=["_m"]).sort_values("_m", ascending=False)
                    return tmp.head(n)

        # Otherwise choose numeric col with most non-null values
        best_col = max(numeric_cols, key=lambda c: pd.to_numeric(df[c], errors="coerce").notna().sum())
        tmp = df.copy()
        tmp["_m"] = pd.to_numeric(tmp[best_col], errors="coerce")
        tmp = tmp.dropna(subset=["_m"]).sort_values("_m", ascending=False)
        return tmp.head(n)

    # ---------- main ----------
    def retrieve(self, question: str, k: int = 10):
        q = question.strip().lower()
        df = self.df

        # ---------- structured filters ----------
        # author: "books by xyz"
        m_author = re.search(r"(books\s+by|by)\s+(.+)$", q)
        if m_author and self.author_col:
            author = m_author.group(2).strip().strip('"')
            df = self._contains_filter(df, self.author_col, author)

        # language: "in english"
        m_lang = re.search(r"(in|language)\s+([a-zA-Z]+)", q)
        if m_lang and self.language_col:
            lang = m_lang.group(2).strip()
            df = self._contains_filter(df, self.language_col, lang)

        # publisher
        m_pub = re.search(r"(published by|publisher)\s+(.+)$", q)
        if m_pub and self.publisher_col:
            pub = m_pub.group(2).strip().strip('"')
            df = self._contains_filter(df, self.publisher_col, pub)

        # genre/category
        if self.genre_col:
            m_genre = re.search(r"(genre|category)\s+(.+)$", q)
            if m_genre:
                g = m_genre.group(2).strip().strip('"')
                df = self._contains_filter(df, self.genre_col, g)
            else:
                # weak genre hints
                for gword in ["fantasy", "mystery", "romance", "thriller", "science", "history", "biography"]:
                    if gword in q:
                        df = self._contains_filter(df, self.genre_col, gword)
                        break

        # title contains: contains "harry"
        m_title = re.search(r"(title contains|contains)\s+\"(.+?)\"", q)
        if m_title and self.title_col:
            df = self._contains_filter(df, self.title_col, m_title.group(2))

        # year constraints
        df = self._apply_year_filter(df, q)

        # ---------- COUNT ----------
        if any(w in q for w in ["how many", "count", "number of"]):
            sample = df.drop(columns=["_row_text"], errors="ignore").head(min(5, len(df))).to_dict(orient="records")
            return {"_type": "count", "_count": int(len(df)), "_sample": sample}

        # ---------- AVERAGE rating ----------
        if ("average rating" in q) or (("avg" in q) and ("rating" in q)) or (("mean" in q) and ("rating" in q)):
            # choose rating column if available; else auto numeric column
            col = self.rating_col if self.rating_col in df.columns else None
            if col:
                vals = self._to_num(df[col]).dropna()
            else:
                # try auto numeric rating-like column
                vals = None
                for c in df.columns:
                    if c == "_row_text":
                        continue
                    if any(w in c.lower() for w in ["rating", "score", "stars"]):
                        v = self._to_num(df[c]).dropna()
                        if len(v):
                            vals = v
                            break
                if vals is None:
                    vals = pd.Series([], dtype="float64")

            avg = float(vals.mean()) if len(vals) else None
            sample = df.drop(columns=["_row_text"], errors="ignore").head(min(5, len(df))).to_dict(orient="records")
            return {"_type": "avg", "_avg": avg, "_sample": sample}

        # ---------- TOP / BEST ----------
        if "top" in q or "best" in q or "most" in q:
            n = self._parse_top_n(q, default=5)

            if "rating" in q or "rated" in q:
                top_df = self._sort_top(df, self.rating_col, n)
                return top_df.drop(columns=["_row_text"], errors="ignore").to_dict(orient="records")

            if "popular" in q or "most" in q:
                top_df = self._sort_top(df, self.rating_count_col, n)
                return top_df.drop(columns=["_row_text"], errors="ignore").to_dict(orient="records")

            if "price" in q:
                top_df = self._sort_top(df, self.price_col, n)
                return top_df.drop(columns=["_row_text"], errors="ignore").to_dict(orient="records")

            if "pages" in q or "longest" in q:
                top_df = self._sort_top(df, self.pages_col, n)
                return top_df.drop(columns=["_row_text"], errors="ignore").to_dict(orient="records")

            # fallback: return first N of filtered df
            return df.drop(columns=["_row_text"], errors="ignore").head(n).to_dict(orient="records")

        # If filters reduced df to a manageable set
        if 0 < len(df) <= 50:
            return df.drop(columns=["_row_text"], errors="ignore").head(k).to_dict(orient="records")

        # ---------- default semantic search ----------
        q_vec = self.vectorizer.transform([question])
        sims = cosine_similarity(q_vec, self.matrix).ravel()
        idx = np.argsort(-sims)[:k]
        return self.df.iloc[idx].drop(columns=["_row_text"], errors="ignore").to_dict(orient="records")
    def execute_plan(self, plan: dict):
        """
        Executes the structured plan on the dataframe.
        Returns:
          - list[dict] rows for list/top/search
          - dict for count/avg/min/max with _type
        """
        df = self.df.copy()

        # helper to find best matching column for "any"
        def best_any_col(keyword: str):
            keyword = (keyword or "").lower()
            if not keyword:
                return None
            # prefer these columns if exist
            for pref in [self.title_col, self.author_col, self.genre_col, self.publisher_col, self.language_col]:
                if pref and pref in df.columns:
                    return pref
            return None

        # Apply filters
        for f in plan.get("filters", []) or []:
            field = (f.get("field") or "any").lower()
            op = (f.get("op") or "contains").lower()
            value = f.get("value")

            # map logical fields to actual columns (best effort)
            col = None
            if field == "title": col = self.title_col
            elif field == "author": col = self.author_col
            elif field == "publisher": col = self.publisher_col
            elif field == "language": col = self.language_col
            elif field == "genre": col = self.genre_col
            elif field == "year": col = self.year_col
            elif field == "rating": col = self.rating_col
            elif field in ("ratings_count", "rating_count"): col = self.rating_count_col
            elif field == "pages": col = self.pages_col
            elif field == "price": col = self.price_col
            elif field == "any":
                col = best_any_col(str(value))

            if not col or col not in df.columns:
                continue

            if op == "contains":
                df = df[df[col].astype(str).str.lower().str.contains(str(value).lower(), na=False)]

            elif op == "eq":
                if field == "year":
                    y = pd.to_numeric(df[col], errors="coerce")
                    df = df[y == int(value)]
                else:
                    df = df[df[col].astype(str).str.lower() == str(value).lower()]

            elif op in ("gt", "gte", "lt", "lte"):
                nums = pd.to_numeric(df[col], errors="coerce")
                v = float(value)
                if op == "gt": df = df[nums > v]
                if op == "gte": df = df[nums >= v]
                if op == "lt": df = df[nums < v]
                if op == "lte": df = df[nums <= v]

            elif op == "between":
                if isinstance(value, list) and len(value) == 2:
                    a, b = value
                    nums = pd.to_numeric(df[col], errors="coerce")
                    df = df[(nums >= float(a)) & (nums <= float(b))]

        intent = (plan.get("intent") or "search").lower()
        limit = int(plan.get("limit") or 10)
        limit = max(1, min(50, limit))

        # Aggregations
        if intent == "count":
            sample = df.drop(columns=["_row_text"], errors="ignore").head(min(5, len(df))).to_dict(orient="records")
            return {"_type": "count", "_count": int(len(df)), "_sample": sample}

        if intent in ("avg", "min", "max"):
            # choose metric column from plan.sort.field if available else rating
            metric = None
            sort = plan.get("sort") or {}
            sf = (sort.get("field") or "").lower()
            if sf == "rating": metric = self.rating_col
            elif sf in ("ratings_count", "rating_count"): metric = self.rating_count_col
            elif sf == "price": metric = self.price_col
            elif sf == "pages": metric = self.pages_col
            elif sf == "year": metric = self.year_col
            else:
                metric = self.rating_col

            if not metric or metric not in df.columns:
                sample = df.drop(columns=["_row_text"], errors="ignore").head(min(5, len(df))).to_dict(orient="records")
                return {"_type": intent, "_value": None, "_sample": sample}

            vals = pd.to_numeric(df[metric], errors="coerce").dropna()
            if len(vals) == 0:
                sample = df.drop(columns=["_row_text"], errors="ignore").head(min(5, len(df))).to_dict(orient="records")
                return {"_type": intent, "_value": None, "_sample": sample}

            if intent == "avg": value = float(vals.mean())
            if intent == "min": value = float(vals.min())
            if intent == "max": value = float(vals.max())

            sample = df.drop(columns=["_row_text"], errors="ignore").head(min(5, len(df))).to_dict(orient="records")
            return {"_type": intent, "_value": value, "_sample": sample}

        # Sorting for list/top/search
        sort = plan.get("sort")
        if sort and isinstance(sort, dict):
            sf = (sort.get("field") or "").lower()
            order = (sort.get("order") or "desc").lower()

            metric = None
            if sf == "rating": metric = self.rating_col
            elif sf in ("ratings_count", "rating_count"): metric = self.rating_count_col
            elif sf == "price": metric = self.price_col
            elif sf == "pages": metric = self.pages_col
            elif sf == "year": metric = self.year_col

            if metric and metric in df.columns:
                tmp = df.copy()
                tmp["_m"] = pd.to_numeric(tmp[metric], errors="coerce")
                tmp = tmp.dropna(subset=["_m"])
                tmp = tmp.sort_values("_m", ascending=(order == "asc"))
                df = tmp

        return df.drop(columns=["_row_text"], errors="ignore").head(limit).to_dict(orient="records")
