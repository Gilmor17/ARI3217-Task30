CREATE TABLE scores (
    id SERIAL PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    flow_duration DOUBLE PRECISION,
    score DOUBLE PRECISION NOT NULL,
    alert BOOLEAN NOT NULL,
    model_version TEXT NOT NULL
);

CREATE DATABASE mlflow;
