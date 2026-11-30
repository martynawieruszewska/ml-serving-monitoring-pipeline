# ml-serving-monitoring-pipeline

End-to-end production ML pipeline: a model served through a FastAPI REST API, every prediction logged to SQLite, data drift detected with a Kolmogorov–Smirnov test, and retraining triggered when drift is found.

**Status:** work in progress – traffic simulation, retraining improvements and a full setup guide are next.