# Before/after: 20261206T064850Z_rank_neural_e5938462 (D) vs 20261216T161851Z_rank_frozen_55f5115b (M7, M8)

## P01: Which studies measured growth of Atlantic salmon reared in tanks?
constraints {"event_type": "observation", "taxon": "salmo_salar", "system": "tank"}; v1 order changed 0, v2 M7_order_changed 1, v2 M8_order_changed 1, v2 M7_top10_changed 0, v2 M8_top10_changed 0, v2 direct 1, v2 inferred 1, v2 inferred_only 0, v2 violations 4
- PMC12561879 text #1 -> v1 D #1, M7 #2, M8 #2 | 
- PMC12586779 text #2 -> v1 D #2, M7 #3, M8 #3 | 
- PMC12779985 text #3 -> v1 D #3, M7 #1, M8 #1 | new event support (explicit, linked-paragraph)
  - witness (Methods / Respirometry setup and protocol; explicit;linked-paragraph): "In total 15 diploid and 15 triploid Atlantic salmon were measured individually in the respirometry setup."
- PMC11940833 text #20 -> v1 D #20, M7 #20, M8 #29 | explicit conflict on taxon (M8 penalty)
- PMC12029335 text #22 -> v1 D #22, M7 #22, M8 #30 | explicit conflict on system (M8 penalty)
- PMC10587284 text #29 -> v1 D #29, M7 #29, M8 #31 | explicit conflict on taxon (M8 penalty)
- PMC9929080 text #31 -> v1 D #31, M7 #31, M8 #32 | explicit conflict on taxon (M8 penalty)

## P02: Which studies measured growth of salmonids reared in tanks?
constraints {"event_type": "observation", "taxon": "salmonidae", "system": "tank"}; v1 order changed 0, v2 M7_order_changed 0, v2 M8_order_changed 1, v2 M7_top10_changed 0, v2 M8_top10_changed 0, v2 direct 0, v2 inferred 1, v2 inferred_only 1, v2 violations 4
- PMC12779985 text #3 -> v1 D #3, M7 #3, M8 #3 | new event support (explicit, linked-paragraph)
  - witness (Methods / Respirometry setup and protocol; explicit;linked-paragraph): "In total 15 diploid and 15 triploid Atlantic salmon were measured individually in the respirometry setup."
- PMC12029335 text #18 -> v1 D #18, M7 #18, M8 #29 | explicit conflict on system (M8 penalty)
- PMC11940833 text #24 -> v1 D #24, M7 #24, M8 #30 | explicit conflict on taxon (M8 penalty)
- PMC10587284 text #27 -> v1 D #27, M7 #27, M8 #31 | explicit conflict on taxon (M8 penalty)
- PMC9929080 text #30 -> v1 D #30, M7 #30, M8 #32 | explicit conflict on taxon (M8 penalty)

## P03: Which experiments sampled whiteleg shrimp in aquaculture ponds?
constraints {"event_type": "observation", "taxon": "whiteleg_shrimp", "system": "pond"}; v1 order changed 0, v2 M7_order_changed 0, v2 M8_order_changed 1, v2 M7_top10_changed 0, v2 M8_top10_changed 1, v2 direct 0, v2 inferred 0, v2 inferred_only 0, v2 violations 7
- PMC12779985 text #7 -> v1 D #7, M7 #7, M8 #26 | explicit conflict on taxon (M8 penalty)
- PMC12561879 text #9 -> v1 D #9, M7 #9, M8 #27 | explicit conflict on system (M8 penalty)
- PMC12717467 text #11 -> v1 D #11, M7 #11, M8 #28 | explicit conflict on taxon (M8 penalty)
- PMC11940833 text #12 -> v1 D #12, M7 #12, M8 #29 | explicit conflict on taxon (M8 penalty)
- PMC9929080 text #23 -> v1 D #23, M7 #23, M8 #30 | explicit conflict on taxon (M8 penalty)
- PMC11068744 text #27 -> v1 D #27, M7 #27, M8 #31 | explicit conflict on system (M8 penalty)
- PMC10587284 text #30 -> v1 D #30, M7 #30, M8 #32 | explicit conflict on taxon (M8 penalty)

## P04: Which experiments sampled penaeid shrimp?
constraints {"event_type": "observation", "taxon": "penaeidae"}; v1 order changed 0, v2 M7_order_changed 0, v2 M8_order_changed 1, v2 M7_top10_changed 0, v2 M8_top10_changed 1, v2 direct 0, v2 inferred 0, v2 inferred_only 0, v2 violations 5
- PMC11940833 text #8 -> v1 D #8, M7 #8, M8 #28 | explicit conflict on taxon (M8 penalty)
- PMC12779985 text #9 -> v1 D #9, M7 #9, M8 #29 | explicit conflict on taxon (M8 penalty)
- PMC12717467 text #12 -> v1 D #12, M7 #12, M8 #30 | explicit conflict on taxon (M8 penalty)
- PMC9929080 text #18 -> v1 D #18, M7 #18, M8 #31 | explicit conflict on taxon (M8 penalty)
- PMC10587284 text #27 -> v1 D #27, M7 #27, M8 #32 | explicit conflict on taxon (M8 penalty)

## P05: Which yellowfin tuna were caught with longline gear?
constraints {"event_type": "capture", "taxon": "thunnus_albacares", "gear": "longline"}; v1 order changed 1, v2 M7_order_changed 1, v2 M8_order_changed 1, v2 M7_top10_changed 0, v2 M8_top10_changed 0, v2 direct 1, v2 inferred 1, v2 inferred_only 0, v2 violations 2
- PMC8321119 text #1 -> v1 D #2, M7 #2, M8 #2 | 
- PMC11068744 text #2 -> v1 D #3, M7 #3, M8 #3 | 
- PMC12025163 text #3 -> v1 D #4, M7 #4, M8 #4 | 
- PMC10586631 text #4 -> v1 D #5, M7 #5, M8 #5 | 
- PMC9929080 text #5 -> v1 D #6, M7 #6, M8 #9 | explicit conflict on taxon (M8 penalty)
- PMC12650498 text #6 -> v1 D #1, M7 #1, M8 #1 | support kept
  - witness (2. Materials and Methods / 2.1. Data Processing / 2.1.3. Data Preprocessing; explicit;linked-section): "To analyze the relationship between catch per unit effort (CPUE) of Thunnus albacares and environmental variables, a comprehensive integration of multi-source datasets was first carried out."
- PMC12772164 text #14 -> v1 D #14, M7 #14, M8 #32 | explicit conflict on taxon (M8 penalty)

## P06: Which articles report albacore caught in the Atlantic Ocean?
constraints {"event_type": "capture", "taxon": "thunnus_alalunga", "fished_in": "atlantic"}; v1 order changed 0, v2 M7_order_changed 0, v2 M8_order_changed 1, v2 M7_top10_changed 0, v2 M8_top10_changed 1, v2 direct 0, v2 inferred 0, v2 inferred_only 0, v2 violations 4
- PMC12650498 text #8 -> v1 D #8, M7 #8, M8 #29 | explicit conflict on taxon (M8 penalty)
- PMC10587284 text #12 -> v1 D #12, M7 #12, M8 #30 | explicit conflict on taxon (M8 penalty)
- PMC10977886 text #13 -> v1 D #13, M7 #13, M8 #31 | explicit conflict on taxon (M8 penalty)
- PMC8434810 text #19 -> v1 D #19, M7 #19, M8 #32 | explicit conflict on taxon (M8 penalty)

## P07: Which articles sampled members of the salmonid family?
constraints {"event_type": "observation", "taxon": "salmonidae"}; v1 order changed 1, v2 M7_order_changed 1, v2 M8_order_changed 1, v2 M7_top10_changed 0, v2 M8_top10_changed 1, v2 direct 0, v2 inferred 2, v2 inferred_only 2, v2 violations 3
- PMC12586779 text #1 -> v1 D #3, M7 #3, M8 #3 | 
- PMC12717467 text #2 -> v1 D #1, M7 #1, M8 #1 | support kept
  - witness (2. Methodology / 2.1. Fish Samples; explicit): "Plasma samples from Atlantic salmon (Salmo salar) were collected from 15 different fish farms in Norway."
- PMC12779985 text #3 -> v1 D #2, M7 #2, M8 #2 | support kept
  - witness (Methods / Respirometry setup and protocol; explicit): "In total 15 diploid and 15 triploid Atlantic salmon were measured individually in the respirometry setup."
- PMC11940833 text #8 -> v1 D #8, M7 #8, M8 #30 | explicit conflict on taxon (M8 penalty)
- PMC9929080 text #11 -> v1 D #11, M7 #11, M8 #31 | explicit conflict on taxon (M8 penalty)
- PMC10587284 text #27 -> v1 D #27, M7 #27, M8 #32 | explicit conflict on taxon (M8 penalty)

## P08: What methods are used to estimate the effects of fishing pressure on marine resources?
constraints {}; v1 order changed 0, v2 M7_order_changed 0, v2 M8_order_changed 0, v2 M7_top10_changed 0, v2 M8_top10_changed 0, v2 direct 0, v2 inferred 0, v2 inferred_only 0, v2 violations 0
