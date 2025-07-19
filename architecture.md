# Architecture & Design

## Existing architecture

PixelProof is an existing Flask application with server-rendered Jinja templates for Home, Dashboard, and Predict. Flask serves static CSS and JavaScript, serves `/api/results` and `/api/predict`, and loads trained scikit-learn artifacts from `models/`. Dashboard visualizations are pre-rendered files under `static/charts/`. The project uses Python, Flask, NumPy, Pillow, and scikit-learn; training additionally uses Matplotlib and Seaborn.

## Design direction

- **Design movement:** Refined dark-mode research dashboard.
- **Core principles:** Preserve the familiar layout; use restrained accents; keep data and actions legible; adapt gracefully to narrow screens.
- **Color philosophy:** Keep the original ink background and indigo highlight, with green and red reserved for authenticity classes.
- **Layout paradigm:** Existing full-width navigation, centered research landing page, and card-based analysis views remain.
- **Signature elements:** Compact pixel monogram, indigo active navigation, and fine grid-like dividers.
- **Interaction philosophy:** Existing links, upload, drag-and-drop, and analysis behavior remain unchanged when model artifacts are available.
- **Animation:** Retain the existing pixel-grid and loading motion; use only small hover/focus transitions.
- **Typography:** Inter with the existing compact heading and readable body hierarchy.
- **Brand essence:** PixelProof helps people inspect image authenticity with a transparent, multi-model comparison; precise, calm, practical.
- **Brand voice:** Clear and evidence-led. Example: “Compare three models on one image.” “Review the model votes before you decide.”
- **Wordmark:** PixelProof wordmark paired with a small two-by-two pixel tile.
- **Signature brand color:** Indigo, retained from the original interface.

## Production runtime

A root `Dockerfile` installs the Python requirements and runs the existing Flask WSGI application with Gunicorn. The listener honors the platform-provided `PORT` (default 3000); `/healthz` is an unauthenticated readiness endpoint. The managed Preview continues to use `python3 app.py`.
