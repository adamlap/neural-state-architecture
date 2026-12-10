# Sensory expectations in a simulated house

`python experiments/sensory_house/study.py` (NumPy for the last two parts). Everything comes from `house.py`, a
minute-by-minute simulation with jittered habits; no real home data. 21 days to learn, then 7 test days with one
injected anomaly each, 10 houses. Each detector reads every stream every 15 minutes and may raise at most 3 alerts
(one per stream per stretch) on any test day.

| Detector | Door at night | Light left on | Boiler at odd hour | Temperature jump | Expected light missing |
|---|---|---|---|---|---|
| Next-value predictor (`PredictiveRegion`) | 0/20 | 1/20 | 0/10 | 10/10 | 0/10 |
| Rare overall (no time of day) | 9/20 | 0/20 | 0/10 | 0/10 | 0/10 |
| `SeasonalBaseline` (hour of day, neighbours pooled) | 20/20 | 10/20 | 10/10 | 10/10 | 0/10 |
| `EventExpectations` (door -> hall light) | | | | | 10/10, 5 false in 10 weeks |

Load attribution (`attribute`, 15-minute averages) recovered every device's watts within a few percent, including a
10 W light on 3% of the time. Situation recall (`SituationSpace`, 4 dimensions) returned moments from the same time of
day 96% of the time.

How the numbers were reached matters: scoring only when a state changed, and treating on/off as 0/1 measurements, gave
the seasonal detector 1/70 and 10/70. Read streams on a clock and pass states as states.

Limits: habits here are regular and the noise is simple; a real house is messier, and what counts as worth an alert
there has to be judged against what people actually wanted to hear about.
