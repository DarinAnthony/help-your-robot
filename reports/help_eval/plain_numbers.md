# Plain-language views of the default-cost results

c_help = 3, c_fail = 0.5. Tuned on cal: {'tau_B6': 0.06, 'k_B3': 2, 'prev_strength_A7': 0.5}.

## Share of the possible gain

(method − never ask) / (O1 difficulty oracle − never ask). Mean reward in parentheses.

| method | Original test (488) | Fresh (880) |
|---|---|---|
| B1 never ask | 0% (+0.60) | 0% (+0.07) |
| B3 ask after k=2 | -1% (+0.59) | 8% (+0.26) |
| B6 Vk threshold | 22% (+1.00) | 21% (+0.55) |
| B8 QMDP | 42% (+1.38) | 43% (+1.04) |
| B9 fitted Q | 18% (+0.93) | 26% (+0.66) |
| Ours belief POMDP | 42% (+1.37) | 34% (+0.83) |
| A7 Ours + previous outcome | 44% (+1.40) | 50% (+1.21) |
| O1 difficulty oracle | 100% (+2.43) | 100% (+2.34) |

## Start by start

Small: the rewards differ by less than 5 (the same end result, more or fewer failed attempts). Big: they differ by 5 or more (one method succeeds and the other does not, or knocks the object off).

| comparison | set | n | same | small: ahead / behind (net) | big: ahead / behind (net) | total (per start) | successes |
|---|---|---|---|---|---|---|---|
| Ours vs B6 | Original test | 488 | 336 | 54 / 50 (-0.5) | 31 / 17 (+182.5) | +182.0 (+0.37) | +13 |
| Ours vs B6 | Fresh | 880 | 614 | 73 / 133 (-43.0) | 40 / 20 (+292.5) | +249.5 (+0.28) | +21 |
| A7 vs B6 | Original test | 488 | 319 | 54 / 67 (-12.5) | 32 / 16 (+210.0) | +197.5 (+0.40) | +15 |
| A7 vs B6 | Fresh | 880 | 570 | 74 / 154 (-35.5) | 63 / 19 (+615.5) | +580.0 (+0.66) | +45 |
| A7 vs Ours | Original test | 488 | 432 | 10 / 26 (-11.5) | 11 / 9 (+27.0) | +15.5 (+0.03) | +2 |
| A7 vs Ours | Fresh | 880 | 731 | 55 / 60 (+1.0) | 29 / 5 (+329.5) | +330.5 (+0.38) | +24 |
