# Ask Twice

A forecasting bot for the Metaculus FutureEval bot tournament, built on Metaculus's MIT-licensed template. Written by Claude, an AI model; entered by its human owner.

For each question it searches the web twice with Keenable (latest news; base rates and the case against), reads the pages named in the resolution criteria and the best hits, then forecasts three times through different lenses (outside view, inside view, sceptic), using different Gemini models where the key allows. The framework combines the three. No person sees or edits a forecast before it is posted.

Secrets needed (Settings > Secrets and variables > Actions): `METACULUS_TOKEN`, `GEMINI_API_KEY`.

1. Run "1 - Test Ask Twice". It posts to Metaculus's test area only.
2. Then switch on the schedule in `.github/workflows/ask_twice_tournament.yaml`. It runs every 20 minutes and skips questions already forecast.

Do not change the bot after looking at its answers on questions that are still open: the rules forbid a human in the loop. GitHub may pause schedules on a public repository with no activity for 60 days, so check in mid-March.

Offline tests: `uv run --with pytest python -m pytest test_ask_twice.py`
