# KickScout

An unofficial Android app for Kickbase. It rates every player from 0 to 100, estimates what a bid has
to be to win him, and places bids, sales and line-ups, each only after a confirmation.

- **Today**: offers, line-up and budget problems, bids that will probably lose, and affordable
  transfers ranked by the points they add to your best eleven
- **Buy** and **Find**: the market and every player, sorted and filtered
- **Team**: the best line-up for the next match, which can be saved to Kickbase, and who to sell
- **Rivals**: ranking, estimated cash, bidding habits and squads, and the running matchday with
  everyone's points, who is playing and who still has to
- **Compare**: two players side by side, the better number of each line highlighted
- **Profit**: what each of your sales this season earned or lost
- **Reminder**: the bell on a player's page rings 15 minutes before his auction ends

Explanations sit behind the ⓘ buttons, and the reason for each part of a score opens on a tap.

This is a self-contained Gradle project. It shares nothing with the rest of the repository.

## The score

| Factor | Weight | What it looks at |
| --- | --- | --- |
| Average points | 25% | Kickbase average, pulled towards the norm when he has played few matches |
| Value for money | 25% | His points against what players at that price usually score |
| Plays reliably | 20% | Starts and minutes in the last 5 matches and the season, plus Kickbase's line-up forecast |
| Next 5 opponents | 15% | Opponent strength from the table and squad value, home or away, nearer matches count more |
| Market trend | 8% | Market value over 7 days and the last day |
| Recent form | 7% | Points in his last 5 matches against his average |

The result is then cut for injury, suspension or rarely playing. The **sell score is 100 minus the
overall score**. A paler ring marks an estimate: the match history is only loaded for the market and your
squad, and for anyone else when you open them.

These weights are judgement and live in [`Scoring.kt`](app/src/main/java/app/kickscout/score/Scoring.kt).

## The check against the past

**Settings > Score check** reads the matches and a year of market values of every player,
about a thousand requests, so it only runs on demand. Only the result is kept on the phone.

- **Score** ([`ScoreCheck.kt`](app/src/main/java/app/kickscout/score/ScoreCheck.kt)): rebuilds the score as
  of each past matchday and compares it with the next five matches, counting points and value for money
  equally. New weights are fitted on other matchdays than they are tested on, and replace the ones above
  only if the 90% interval of their advantage lies above zero.
- **Market values** ([`ValueForecast.kt`](app/src/main/java/app/kickscout/score/ValueForecast.kt)): forecasts
  the change over three evenings from the recent daily changes, the value, the average and the last match.
  Forecasts are shown only if they beat the best of three simple rules on the latest 30% of days.

It cannot see past injuries or line-up forecasts, which nobody archives, nor players who have left the
league. In simulated seasons (`PastTest`) the forecast is rejected when values move at random. Neither part has been
run on real Kickbase data yet, because that needs a login.

## The win chance

Kickbase's own listings go to the highest bid. The app reads every manager's purchases of the past
year, looks up the player's market value at that moment and fits how far the best rival bid lies above
market value ([`BidModel.kt`](app/src/main/java/app/kickscout/score/BidModel.kt)). Market value and the
weekly trend are used only if they predicted your league's earlier auctions better than doing without.

- It needs 15 auctions won by others. Below that it shows no number.
- Your own wins only say that nobody bid more, and count as that.
- Auctions without any bid appear in no transfer list, so at first the chance reads too low. The app
  notes the listings it sees and counts those nobody bought, so this shrinks with use.
- The bid screen says how its past advice would have done on auctions it had not seen.
- In simulated leagues (`BidModelTest`), bids at the 80% price won 76 to 84% on average. A single league
  with 30 auctions ranged from 67 to 88%.

Listings by other managers have no win chance: the seller decides.

## What the phone keeps

The last refresh of each league is saved, so the app opens with it and updates in the background.
Trading is blocked until that update is through. Logging out deletes it. The password is never stored.

The matchday page asks again every minute, only while it is open and a match is on.

Alerts are off until switched on in the settings (the gear at the top). Then a background job reads the league about every two hours. Android
decides the exact moment, so an auction can end between two checks. A reminder for a single auction uses an exact alarm instead and
is set again after a restart of the phone.

## Bids, sales and line-ups

A bid, sale or line-up is sent once and never repeated by itself. If the answer gets lost, the app says so and
reloads, because a second attempt could sell or pay twice. The endpoints come from Kickbase's web
client. The tests run them against a fake server, not against Kickbase.

## Design

The rules stand at the top of [`Theme.kt`](app/src/main/java/app/kickscout/ui/Theme.kt), and the parts every
screen is built from in [`Blocks.kt`](app/src/main/java/app/kickscout/ui/Blocks.kt). `LookTest` photographs every
view in both themes, on a small phone with large text and on a tablet. Look at `app/build/screens` after changing one.

## Build

Needs JDK 17+ and an Android SDK (`ANDROID_HOME`).

```bash
./gradlew testDebugUnitTest   # screenshots land in app/build/screens
./gradlew assembleRelease     # app/build/outputs/apk/release/app-release.apk
```

## Icons and typeface

The `i_*.xml` drawables are Google's Material Icons, Apache License 2.0. The typeface is
[Inter](https://github.com/rsms/inter), cut down to Latin letters, under the SIL Open Font License
([`inter_license.txt`](app/src/main/assets/inter_license.txt)).

## Kickbase API

Kickbase documents no public API and can change it at any time. Fields were cross-checked against
Kickbase's web client (play.kickbase.com),
[kickbase-api-doc](https://github.com/kevinskyba/kickbase-api-doc) (MIT, source of the captured
payloads in `app/src/test/resources`) and
[Kickbase-Insights](https://github.com/casudo/Kickbase-Insights). They are documented in
[`Dto.kt`](app/src/main/java/app/kickscout/data/Dto.kt).
