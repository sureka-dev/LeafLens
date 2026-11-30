# EDA summary (T3)

## Missing / unknown values (schema fields)
```
                missing  'unknown'
plant_species         0          0
label                 0          0
capture_device        0       4362
location_group        0       4362
lighting_group        0       4362
annotator             0          0
license               0          0
```

## Class counts
```
label
tomato_septoria_leaf_spot    1771
tomato_healthy               1585
tomato_early_blight          1000
```

## Quality statistics by lighting group
```
lighting_group    unknown
blur_score count   4356.0
           mean    2062.9
           std     1649.2
           min       50.2
           25%      716.8
           50%     1555.4
           75%     2825.4
           max     7285.0
brightness count   4356.0
           mean     120.9
           std       15.8
           min       75.0
           25%      112.0
           50%      119.0
           75%      127.6
           max      187.9
contrast   count   4356.0
           mean      37.0
           std       11.3
           min       11.5
           25%       27.8
           50%       38.6
           75%       44.5
           max       72.2
```

## Outliers
- blurry images: 2; too dark: 0; too bright: 0

## Grouping & leakage risks
- 2098 plant groups; 758 groups hold several photos (largest = 8). Random image-level splitting would leak these into test -> splits are by group_id.
- groups with near-duplicate photos across different plant ids merged: 26 images involved.
- groups containing more than one label (check these by hand): 1
- class imbalance ratio (largest/smallest): 1.8
- feature leakage: the model only sees pixels. lighting_group / device are NEVER model inputs, but they can correlate with the label (see Fig 1) - a classifier may learn 'warm = diseased'. Check Fig 1 and report any class that was only photographed in one lighting condition.
- time ordering: capture_time found for 0 images (EXIF). If photos of one class were all taken on one day, mention it as a limitation.