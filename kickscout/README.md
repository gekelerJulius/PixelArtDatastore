# KickScout

An Android app that rates every Kickbase player from 0 to 100 and shows who to buy from your
transfer market and who to sell from your squad. Unofficial and read-only: it never bids or sells.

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
overall score**. A `~` marks an estimate: the match history is only loaded for the market and your
squad, and for anyone else when you open them.

The weights are judgement, not fitted to past results. They are all in
[`Scoring.kt`](app/src/main/java/app/kickscout/score/Scoring.kt).

## Build

Needs JDK 17+ and an Android SDK (`ANDROID_HOME`).

```bash
./gradlew testDebugUnitTest   # screenshots land in app/build/screens
./gradlew assembleRelease     # app/build/outputs/apk/release/app-release.apk
```

## Kickbase API

Kickbase documents no public API and can change it at any time. Fields were cross-checked against
Kickbase's web client (play.kickbase.com),
[kickbase-api-doc](https://github.com/kevinskyba/kickbase-api-doc) (MIT, source of the captured
payloads in `app/src/test/resources`) and
[Kickbase-Insights](https://github.com/casudo/Kickbase-Insights). They are documented in
[`Dto.kt`](app/src/main/java/app/kickscout/data/Dto.kt).
