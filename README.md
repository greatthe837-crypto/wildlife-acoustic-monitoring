# Wildlife Acoustic Monitoring — AI-connected starter

This corrected project adds a real BirdNET backend endpoint and robust upload/error handling.
It does not fabricate a species result when inference fails.

## Important hosting note
BirdNET inference is resource-intensive. The Render service is configured as a Starter instance (not a free tier) because free instances can sleep and may not have sufficient memory/CPU for model inference. Depending on current Render resource limits and dependency compatibility, deployment may need a larger instance or an alternative inference host.

## Deploy
1. Upload these project files to a GitHub repository.
2. In Render choose **New > Blueprint**, connect the repo, and review the `render.yaml`.
3. Deploy and wait for build.
4. Visit your service URL; `/health` should return status `ok`.
5. Test audio upload from the homepage.

The first analysis downloads/initializes model resources and may take a while.

## Locally
Python 3.11 recommended. Install dependencies, then `python app.py`.

## Limitations
BirdNET is an acoustic classifier, not an infallible exact-identification oracle. The model's score is not calibrated as a probability of correctness. This backend is BirdNET-based; it is especially appropriate for birds and supported animal sound classes. Results may vary with noise, clip length, recording quality, and species.
