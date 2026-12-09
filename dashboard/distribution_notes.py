"""Read-only interpretation of the saved train/validation price comparison."""
import math


def price_range(lower, upper):
    def gbp(value):
        return f'£{value:,.2f}'.removesuffix('.00')
    if math.isinf(lower):
        return f'below {gbp(upper)}'
    if math.isinf(upper):
        return f'{gbp(lower)} and above'
    return f'{gbp(lower)} to below {gbp(upper)}'


def distribution_notes(bins, composition, variation):
    """Use frozen proportions and joint manufacturer/bin shares, never refit."""
    if bins.empty or composition.empty or variation.empty:
        return ['Distribution interpretation unavailable: saved comparison is empty.']
    ordered = bins.sort_values('bin_id', kind='stable')
    delta = ordered['validation_minus_train']
    tv = float(variation['total_variation'].iloc[0])
    notes = [f'Total variation is {tv:.5f} ({100 * tv:.2f}% of binned probability mass). '
             'Zero indicates identical bin proportions and one indicates disjoint bin distributions.']
    if math.isclose(float(delta.abs().max()), 0, abs_tol=1e-12):
        notes.append('All saved bin proportions agree within numerical tolerance.')
        return notes
    for index, direction in ((delta.idxmax(), 'increase'), (delta.idxmin(), 'decrease')):
        row = ordered.loc[index]
        value = float(row['validation_minus_train'])
        if (direction == 'increase' and value <= 0) or (direction == 'decrease' and value >= 0):
            continue
        label = price_range(row['lower_gbp'], row['upper_gbp'])
        notes.append(f'Largest {direction}: {label}; training {100 * row["train_proportion"]:.2f}%, '
                     f'validation {100 * row["validation_proportion"]:.2f}% '
                     f'({100 * value:+.3f} percentage points).')
        block = composition[composition['bin_id'].eq(row['bin_id'])]
        pivot = block.pivot(index='manufacturer', columns='partition', values='share_of_all_partition_rows')
        if {'train', 'validation'}.issubset(pivot.columns):
            contributions = (pivot['validation'].fillna(0) - pivot['train'].fillna(0)).sort_index()
            # Select the largest same-direction contribution, not a causal attribution.
            maker = contributions.idxmax() if value > 0 else contributions.idxmin()
            notes.append(f'{maker} contributes {100 * contributions.loc[maker]:+.3f} percentage points '
                         'to this bin difference in joint manufacturer/price-bin share.')
    overall = composition[['partition', 'manufacturer', 'manufacturer_share']].drop_duplicates()
    shares = overall.pivot(index='manufacturer', columns='partition', values='manufacturer_share')
    if {'train', 'validation'}.issubset(shares.columns):
        changes = (shares['validation'].fillna(0) - shares['train'].fillna(0)).sort_index()
        maker = changes.abs().idxmax()
        notes.append(f'Largest overall manufacturer-share shift: {maker}, '
                     f'{100 * changes.loc[maker]:+.3f} percentage points. '
                     'Joint bin contributions can reflect both manufacturer mix and within-manufacturer price variation.')
    notes.append('These descriptive differences do not establish causality or explain prediction errors on their own.')
    return notes
