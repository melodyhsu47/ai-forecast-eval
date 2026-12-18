import numpy as np
from scipy.sparse.csgraph import connected_components

from ..contracts import RankingResult
from .base import RankingMethod

def solve_weighted_effects(loss, w):

    # solves the weighted regression given a loss/weight matrices

    sizes = w.sum(axis=0)
    weights = w / sizes

    event_mean = (w * loss).sum(axis=0) / sizes

    # weights @ w.T = observations
    normal = np.diag(w.sum(axis=1)) - weights @ w.T

    rhs = (w * loss).sum(axis=1) - w @ event_mean

    # fix first forecaster effect to 0

    effects = np.zeros(len(rhs))

    effects[1:] = np.linalg.solve(
        normal[1:, 1:],
        rhs[1:]
    )

    # recover question effects

    event_effects = event_mean - effects @ weights

    return effects, event_effects

class WeightedFixedEffectsBrier(RankingMethod):

    def __init__(
        self, *,
        weighting='forecaster',
        variance_floor=1e-4,
        event_floor=0.01,
        random_state=None
    ):
        super().__init__(random_state=random_state)

        if weighting not in (
            'uniform',
            'forecaster',
            'market_event',
            'forecaster_market'
        ):
            raise ValueError('Unknown weighting policy')

        if not np.isfinite(variance_floor) or variance_floor <= 0:
            raise ValueError('variance_floor must be positive and finite')

        if not np.isfinite(event_floor) or event_floor <= 0:
            raise ValueError('event_floor must be positive and finite')

        self.weighting = weighting
        self.variance_floor = variance_floor
        self.event_floor = event_floor

    def fit(self, data):
        self._result = None

        use_market = self.weighting in ('market_event','forecaster_market')

        use_forecaster = self.weighting in ('forecaster','forecaster_market')

        if use_market and data.market_forecasts is None:
            raise ValueError('This weighting policy requires market forecasts')

        observed = np.isfinite(data.forecasts)
        counts = observed.sum(axis=1)
        active = counts > 0
        used = observed.any(axis=0)

        scores = np.full(len(counts), np.nan)

        mask = observed[active][:, used].astype(float)

        # check for connectivity

        shared = mask @ mask.T

        components = connected_components(
            shared,
            directed=False,
            return_labels=False
        )

        diagnostics = {
            'observation_counts': counts.tolist(),
            'observed_components': int(components),
            'weighting': self.weighting
        }

        if components == 1:
            loss = np.nan_to_num((
                data.forecasts[active][:, used] - data.outcomes[used])**2)

            # question-specific variance

            event_scale = np.ones(mask.shape[1])

            if use_market:
                market_loss = (data.market_forecasts[used] - data.outcomes[used])**2
                event_scale = np.maximum(market_loss, self.event_floor)

            # forecaster-specific variance

            forecaster_scale = np.ones(mask.shape[0])

            if use_forecaster:

                # first solve for alpha/beta using regular OLS, then
                # compute residuals. then finally construct the weights which
                # are 1/var

                alpha, beta = solve_weighted_effects(loss, mask)
                residual = (loss - alpha[:, None] - beta[None, :])

                raw_scale = (mask*residual**2 / event_scale).sum(axis=1) / counts[active]

                forecaster_scale = np.maximum(raw_scale, self.variance_floor)

                diagnostics['forecaster_scales'] = (forecaster_scale.tolist())

            w = mask / (forecaster_scale[:, None]*event_scale[None, :])

            alpha, beta = solve_weighted_effects(loss, w)

            scores[active] = -(alpha + beta.mean())

            diagnostics['min_weight'] = float(w[mask > 0].min())
            diagnostics['max_weight'] = float(w.max())

        self._result = RankingResult(
            data.forecaster_ids,
            scores,
            diagnostics
        )

        return self

















































