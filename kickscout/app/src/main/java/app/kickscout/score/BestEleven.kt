package app.kickscout.score

data class Pick(val player: PlayerFacts, val expected: Int)
data class Eleven(val formation: String, val picks: List<Pick>, val bench: List<Pick>) {
    val expected = picks.sumOf { it.expected }
}

/** The formation and players with the most points to be expected in the next match. */
object BestEleven {
    /** Kickbase's own list, from /v4/config. */
    private val FORMATIONS =
        listOf("4-4-2", "4-2-4", "3-4-3", "4-3-3", "5-3-2", "3-5-2", "5-4-1", "4-5-1", "3-6-1", "5-2-3")

    fun of(squad: List<Pair<PlayerFacts, ScoreCard>>): Eleven? {
        val picks = squad.map { (player, card) -> Pick(player, expected(player, card)) }.sortedByDescending { it.expected }
        val byPosition = picks.groupBy { it.player.position }
        return FORMATIONS.mapNotNull { formation ->
            val need = listOf(1) + formation.split('-').map(String::toInt)
            val chosen = need.flatMapIndexed { i, n -> byPosition[i + 1].orEmpty().take(n) }
            if (chosen.size == 11) Eleven(formation, chosen, picks - chosen.toSet()) else null
        }.maxByOrNull { it.expected }
    }

    private fun expected(player: PlayerFacts, card: ScoreCard): Int {
        // The forecast is about exactly this match; reliability over the season stands in without it.
        val plays = when (player.probability) {
            1 -> 0.95; 2 -> 0.8; 3 -> 0.5; 4 -> 0.2; 5 -> 0.0
            else -> (card.factors.find { it.factor == Factor.STARTS }?.value ?: 50) / 100.0 * availability(player.status).first
        }
        val opponent = card.fixtures.firstOrNull()?.let { 1 + (50 - it.difficulty) / 250.0 } ?: 1.0
        return (player.averagePoints * plays * opponent).toInt()
    }
}
