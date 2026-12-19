from prometheus_client import Counter, Histogram

PREDICTIONS = Counter("predictions", "Number of flows scored")
ALERTS = Counter("alerts", "Number of flows flagged as attacks")
LATENCY = Histogram("prediction_latency_seconds", "Time taken to score a flow")
INPUTS = Histogram(
    "prediction_input",
    "Input values received (here: flow duration in seconds)",
    buckets=[0.0001, 0.001, 0.01, 0.1, 1, 5, 10, 30, 60, 120],
)
