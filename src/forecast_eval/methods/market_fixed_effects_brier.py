import numpy as np
#from scipy.sparse.csgraph import connected_components

from ..contracts import RankingResult, ObservedForecasts
from .base import RankingMethod
from .fixed_effects_brier import FixedEffectsBrier


class MarketFixedEffectsBrier(RankingMethod):
    # this method computes a separate fixed effect against the
    # market forecaster, rather than only applying a fixed effect
    # if all the forecasts are in one connected component

    def fit(self, data):
        self._result = None

        if data.market_forecasts is None:
            raise ValueError(
                "MarketFixedEffectsBrier requires market forecasts"
            )

        # 1. prepend market forecasts to participant forecasts
        forecasts = np.vstack([data.market_forecasts,
                               data.forecasts])

        # 2. make sure there's no other forecaster that coincidentally has
        # an id like the market's id
        market_id = "__market__"

        while market_id in data.forecaster_ids:
            market_id += "_"

        forecaster_ids = (market_id,) + data.forecaster_ids 

        # 3. construct a new forecasts object
        augmented = ObservedForecasts(
            forecaster_ids=forecaster_ids,
            event_ids=data.event_ids,
            forecasts=forecasts,
            outcomes=data.outcomes
        )

        fitted = FixedEffectsBrier().fit(augmented).result()
        scores = fitted.scores[1:] # don't want the market's scores

        # 4. some useful info
        diagnostics = {
            "observation_counts":fitted.diagnostics["observation_counts"][1:],
            "observed_components":fitted.diagnostics["observed_components"],
            "market_score":float(fitted.scores[0])
        }

        self._result = RankingResult(
            data.forecaster_ids,
            scores,
            diagnostics=diagnostics
        )



        return self



























