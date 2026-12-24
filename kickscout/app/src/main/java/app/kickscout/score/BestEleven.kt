package app.kickscout.score

data class Pick(val player: PlayerFacts, val expected: Int)
data class Eleven(val formation: String, val picks: List<Pick>, val bench: List<Pick>) {
    val expected = picks.sumOf { it.expected }
}

/** The formation and players with the most points to be expected, per match, over the coming matches. */
object BestEleven {
    /** Kickbase's own list, from /v4/config. */
    private val FORMATIONS =
        listOf("4-4-2", "4-2-4", "3-4-3", "4-3-3", "5-3-2", "3-5-2", "5-4-1", "4-5-1", "3-6-1", "5-2-3")

    /** One match for a line-up, which can change every week; five to judge a transfer, which cannot. */
    fun of(squad: List<Pair<PlayerFacts, ScoreCard>>, matches: Int = 1): Eleven? {
        val picks = squad.map { (player, card) -> Pick(player, expected(player, card, matches)) }.sortedByDescending { it.expected }
        val byPosition = picks.groupBy { it.player.position }
        return FORMATIONS.mapNotNull { formation ->
            val need = listOf(1) + formation.split('-').map(String::toInt)
            val chosen = need.flatMapIndexed { i, n -> byPosition[i + 1].orEmpty().take(n) }
            if (chosen.size == 11) Eleven(formation, chosen, picks - chosen.toSet()) else null
        }.maxByOrNull { it.expected }
    }

    private fun expected(player: PlayerFacts, card: ScoreCard, matches: Int): Int {
        // The forecast is about exactly this match; reliability over the season stands in without it.
        val plays = when (player.probability.takeIf { matches == 1 }) {
            1 -> 0.95; 2 -> 0.8; 3 -> 0.5; 4 -> 0.2; 5 -> 0.0
            else -> (card.factors.find { it.factor == Factor.STARTS }?.value ?: 50) / 100.0 * availability(player.status).first
        }
        val opponent = card.fixtures.take(matches).ifEmpty { null }?.let { 1 + (50 - it.map { f -> f.difficulty }.average()) / 250 } ?: 1.0
        return (player.averagePoints * plays * opponent).toInt()
    }
}
