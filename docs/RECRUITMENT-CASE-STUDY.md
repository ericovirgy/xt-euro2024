# Case study: a progressive full back

*A demonstration on UEFA Euro 2024 open data. It is not Estoril Praia data and no club has used it.*

## The question

"We like how Maximilian Mittelstädt moved the ball forward at Euro 2024. Which other full backs in the data
have a similar profile and deserve video review?"

## Data and method

35 full and wing backs with at least 270 minutes. 18 indicators per 90, shrunk towards the full-back average,
standardised, and ranked by distance to the reference (see [METHODOLOGY](METHODOLOGY.md)).

## Reference profile (331 minutes, 4 matches)

| Indicator | Per 90 | Percentile among full backs |
|---|---|---|
| Progressive passes | 5.44 (90% interval 4.21 to 6.91) | 94 |
| Passes into the box | 2.18 | 94 |
| Progressive carries | 2.45 (0.53 to 4.53) | 83 |
| Ball recoveries | 6.26 | 100 |
| xT added | 0.190 (0.100 to 0.291) | 94 |

## Candidates

| Player | Minutes | Distance | Where he is close | Where he differs |
|---|---|---|---|---|
| Kieran Trippier | 469 | 0.96 | xG assisted, pass volume, passes into box | far fewer progressive carries (9th percentile), fewer shots and recoveries |
| Alexander Bah | 296 | 0.99 | progressive passes (97th), pass volume | fewer recoveries, less xT from passes |
| Stefan Posch | 391 | 1.00 | progressive passes (91st), box entries | fewer recoveries, more tackles and interceptions (91st), lower pass completion |

(Kimmich comes fourth at 1.05, with clearly more key passes: 100th percentile.)

## How sure are we?

- Differences in distance between these candidates are tiny (0.96 to 1.09 for the first five). Treat them as
  a set, not an order.
- **xT added does not separate full backs in this sample**: after shrinkage every full back gets the group
  mean. Do not rank them on xT alone.
- Posch's xT interval runs from 0.01 to 0.42 per 90: four matches say very little.
- Progressive passing and carrying are among the more repeatable indicators (split-half r 0.51 and 0.79).

## For the scouting meeting

1. **Watch Posch** if the priority is progression with more ball-winning.
2. **Watch Bah** if the priority is progressive passing; check his carrying on video.
3. **Trippier** matches the passing profile but not the carrying one.

Video must answer what the data cannot: role instructions, side of the pitch, defensive positioning, pace,
and level of opposition. Age, contract and cost are not in this data and would filter the list first.
