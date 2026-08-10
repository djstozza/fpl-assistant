# Scoring rules

Sourced from the FPL Draft API's `bootstrap-static` settings (2026/27
season), which shares the same underlying player-scoring engine as classic
FPL -- game structure (draft vs. budget) differs, scoring does not.

## Points for playing

1 point for playing up to 60 minutes, 2 points for playing 60 minutes or
more (excluding stoppage time), in a given gameweek.

## Goals and assists

Goals are worth different amounts by position -- 10 points for
goalkeepers, 6 for defenders, 5 for midfielders, 4 for forwards -- with
scarcer-from-that-position goals worth more. An assist is worth 3 points
regardless of position.

## Clean sheets

A clean sheet (the player's team doesn't concede while they're on the
pitch for at least 60 minutes) is worth 4 points for goalkeepers and
defenders, 1 point for midfielders, and 0 points for forwards.

## Defensive contribution

A newer scoring category, separate from clean sheets, rewarding
defensive work regardless of whether the team keeps a clean sheet:

- Defenders get 2 points in a match where their combined tackles,
  interceptions, clearances, and blocks reaches 10.
- Midfielders and forwards get 2 points in a match where their combined
  tackles, interceptions, and ball recoveries reaches 12.
- Goalkeepers are not eligible for this category.

This matters for transfer/captaincy decisions on defensively active
players (e.g. a ball-playing centre-back or a defensive midfielder) who
may not score or assist often but can hit this threshold most matches --
a source of low-variance, low-ownership points that raw goals/assists
stats alone won't surface.

## Bonus points

The 3 best-performing players in each match, per the Bonus Points System
(BPS) which weighs a wide range of in-game actions (including defensive
contribution actions), get bonus points: 3 for the best, 2 for the second
best, 1 for the third best.

## Goals conceded

Goalkeepers and defenders lose 1 point for every 2 goals their team
concedes while they're on the pitch. Midfielders and forwards are not
penalised for goals conceded.

## Saves

Goalkeepers get 1 point for every 3 saves made.

## Cards and errors

A yellow card costs 1 point, a red card costs 3 points. An own goal
costs 2 points, a missed penalty costs 2 points. A saved penalty is
worth 5 points to the goalkeeper.
