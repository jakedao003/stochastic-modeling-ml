# Monte Carlo Methods and Gradient Boosting for Derivatives Pricing

Monte Carlo paths under the Heston model estimate the probability that gold closes the hour at or above its opening price. Gradient-boosted trees test whether recent price moves improve a geometric Brownian motion baseline.

![Gold price distributions over 15 minutes. Blue is below the strike and orange is at or above it.](README/simulation.png)

On 47 walk-forward forecasts, the baseline had a lower Brier score than the boosted trees (0.151 vs. 0.161).

```sh
python -m pip install -r requirements.txt
python run.py
```
