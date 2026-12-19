import logging
import os

import psycopg

logger = logging.getLogger(__name__)

INSERT_SQL = """
    INSERT INTO scores (flow_duration, score, alert, model_version)
    VALUES (%s, %s, %s, %s)
"""


def save_score(flow_duration, score, alert, model_version):
    url = os.environ.get("DATABASE_URL")
    if not url:
        logger.debug("DATABASE_URL not set; score not stored")
        return
    try:
        with psycopg.connect(url) as conn:
            conn.execute(INSERT_SQL, (flow_duration, score, alert, model_version))
    except psycopg.Error:
        logger.exception("Could not store the score")
