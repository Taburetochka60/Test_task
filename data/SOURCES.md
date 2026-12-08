# Data provenance

- `routes.json`: trail ids, names, distances and durations follow the [CNIG Picos de Europa](https://parquesnacionales.cnig.es/picos-de-europa) route list. Canal de Camburero is 9 km one-way there; the file doubles it for a walking return. The Ruta del Cares entry (Poncebos – Caín, one-way) was added for the demo and should be checked against CNIG before real use. Coordinates are approximate weather sample points, and difficulty levels are a simulation setting.
- `gear_catalog.json`: synthetic equipment rules (December baseline + long-route and windy-day additions) and rental stock.
- Forecasts inside `scenarios/*.json` are synthetic snapshots (peak hourly rain in mm, peak gusts in km/h during the hike). With `"weather_source": "live"` the same tool calls [Open-Meteo](https://open-meteo.com/en/docs) instead; dates must then be within its forecast horizon.
