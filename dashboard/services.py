"""Read-only presentation helpers and saved-model listing replay."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.features import RAW_PREDICTORS
from src.models import INTERVAL_COLUMNS, VARIANCE_COLUMNS, point_metrics

REPLAY_FIELDS = ('raw_mean', 'scored_mean', *INTERVAL_COLUMNS, *VARIANCE_COLUMNS)
RTOL, ATOL = 1e-9, 1e-6


@dataclass
class ListingState:
    selection: tuple | None = None
    estimate: dict | None = None
    revealed: bool = False

    def select(self, listing_id, method):
        selection = (listing_id, method)
        if selection != self.selection:
            self.selection, self.estimate, self.revealed = selection, None, False

    def set_estimate(self, result):
        self.estimate, self.revealed = result, False

    def reveal(self):
        if self.estimate is None:
            raise ValueError('Estimate before revealing the recorded price.')
        self.revealed = True


def replay(bundle, listing, saved):
    """Predict with allowed inputs only; compare all supported saved outputs."""
    if len(listing) != 1 or len(saved) != 1:
        raise ValueError('A unique listing and saved prediction are required.')
    allowed = ('manufacturer', 'year') if bundle.method == 'baseline' else RAW_PREDICTORS
    result = bundle.predict(listing.loc[:, list(allowed)])
    values = {field: float(result[field][0]) for field in REPLAY_FIELDS}
    for field, value in values.items():
        np.testing.assert_allclose(value, float(saved.iloc[0][field]), rtol=RTOL, atol=ATOL, equal_nan=True, err_msg=field)
    return values


def provenance(bundle, listing):
    if bundle.preprocessor is not None:
        result = bundle.preprocessor.describe_listing(listing)
        result['used'] = True
        return result
    row = listing.iloc[0]
    return pd.DataFrame([dict(field=field, source_file=row['source_file'], source_row=row['source_row'],
                              raw_value=row.get(f'raw_{field}', row[field]), canonical_value=row[field],
                              used=field in ('manufacturer', 'year'), encoding_note='Baseline lookup' if field in ('manufacturer','year') else 'Unused by baseline')
                         for field in RAW_PREDICTORS])


def select_predictions(frame, model, partition, filters):
    result = frame.loc[frame.model.eq(model) & frame.partition.eq(partition)]
    for field, selected in filters.items():
        if selected:
            result = result.loc[result[field].astype('string').fillna('__MISSING__').isin(selected)]
    return result.copy()


def filtered_metrics(frame):
    if frame.empty:
        return dict(n=0, mae=np.nan, rmse=np.nan, r2=np.nan)
    return point_metrics(frame.actual_price, frame.scored_mean)


def export_predictions(frame, filters):
    """Preserve exact displayed rows and embed the filter and sample context."""
    import json
    result = frame.copy()
    result['filter_definition'] = json.dumps(filters, sort_keys=True)
    result['filtered_n'] = len(frame)
    return result.to_csv(index=False).encode('utf-8')
