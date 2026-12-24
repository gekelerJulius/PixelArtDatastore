package app.kickscout.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.SegmentedButton
import androidx.compose.material3.SegmentedButtonDefaults
import androidx.compose.material3.SingleChoiceSegmentedButtonRow
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import app.kickscout.data.Snapshot
import app.kickscout.data.lineupChange
import app.kickscout.score.Eleven
import app.kickscout.score.Pick
import app.kickscout.score.ScoreCard

@Composable
internal fun Team(state: UiState, snapshot: Snapshot, onOpen: (String) -> Unit, onTrade: (Trade) -> Unit) {
    var page by rememberSaveable { mutableIntStateOf(0) }
    Column(Modifier.fillMaxSize()) {
        SingleChoiceSegmentedButtonRow(Modifier.fillMaxWidth().padding(16.dp, 12.dp, 16.dp, 4.dp)) {
            listOf("Best line-up", "Who to sell").forEachIndexed { i, label ->
                SegmentedButton(page == i, { page = i }, SegmentedButtonDefaults.itemShape(i, 2), icon = {}) { Text(label, maxLines = 1) }
            }
        }
        if (page == 0) Lineup(state, snapshot, onOpen, onTrade) else LazyColumn(Modifier.fillMaxSize(), contentPadding = PaddingValues(bottom = 24.dp)) {
            if (snapshot.sell.isEmpty()) item { Notice("No players yet.") }
            items(snapshot.sell, key = { it.player.id }) {
                PlayerRow(it, selling = true) { onOpen(it.player.id) }
                HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant)
            }
        }
    }
}

@Composable
private fun Lineup(state: UiState, snapshot: Snapshot, onOpen: (String) -> Unit, onTrade: (Trade) -> Unit) {
    val eleven = snapshot.eleven ?: return Notice("Your squad cannot fill any of Kickbase's formations yet.")
    val cards = snapshot.sell.associate { it.player.id to it.card }
    val change = remember(snapshot) { snapshot.lineupChange() } ?: return
    val incoming = change.incoming.map { it.player.id }.toSet()
    var asking by remember { mutableStateOf(false) }
    val quiet = MaterialTheme.colorScheme.onSurfaceVariant
    LazyColumn(Modifier.fillMaxSize(), contentPadding = PaddingValues(bottom = 24.dp)) {
        item {
            Column(Modifier.padding(16.dp, 8.dp), Arrangement.spacedBy(4.dp)) {
                Text("${eleven.formation}, about ${eleven.expected} points", style = MaterialTheme.typography.titleLarge)
                Text(
                    if (incoming.isEmpty()) "These eleven are already set in Kickbase."
                    else "About ${change.gain} more than the ${snapshot.lineup.size} players set in Kickbase now. New ones are highlighted.",
                    color = quiet, style = MaterialTheme.typography.bodyMedium,
                )
            }
        }
        item { Pitch(eleven, cards, incoming, onOpen) }
        if (incoming.isNotEmpty()) item {
            Button({ asking = true }, Modifier.fillMaxWidth().padding(16.dp, 12.dp), enabled = state.fresh && !state.trading) {
                Text(if (state.trading) "Sending…" else "Use this line-up in Kickbase")
            }
        }
        if (eleven.bench.isNotEmpty()) item { Heading("Bench") }
        items(eleven.bench, key = { it.player.id }) { pick ->
            Row(
                Modifier.fillMaxWidth().clickable { onOpen(pick.player.id) }.padding(16.dp, 8.dp),
                Arrangement.spacedBy(12.dp), Alignment.CenterVertically,
            ) {
                Photo(pick.player, 38.dp)
                Text("${POSITIONS[pick.player.position] ?: "?"} ${pick.player.name}", Modifier.weight(1f), maxLines = 1, overflow = TextOverflow.Ellipsis)
                cards[pick.player.id]?.fixtures?.firstOrNull()?.let { FixtureChip(it) }
                Text("${pick.expected} pts", fontWeight = FontWeight.Medium)
            }
        }
        item {
            Text(
                "Expected points are his average, times his chance to start, adjusted for the next opponent.",
                Modifier.padding(16.dp), color = quiet, style = MaterialTheme.typography.bodySmall,
            )
        }
    }
    if (asking) AlertDialog(
        { asking = false },
        { Button({ asking = false; onTrade(Trade.SetLineup(eleven.formation, eleven.picks.map { it.player.id })) }) { Text("Set line-up") } },
        dismissButton = { TextButton({ asking = false }) { Text("Cancel") } },
        title = { Text("Replace your line-up?") },
        text = {
            Text(
                "In: ${change.incoming.joinToString { it.player.name }}." +
                    if (change.outgoing.isEmpty()) "" else "\n\nOut: ${change.outgoing.joinToString { it.player.name }}.",
            )
        },
    )
}

private val GRASS = Color(0xFF1C4A33)
private val CHALK = Color(0x40FFFFFF)

/** Forwards on top. The grass is dark in both themes, so everything on it is white. */
@Composable
private fun Pitch(eleven: Eleven, cards: Map<String, ScoreCard>, incoming: Set<String>, onOpen: (String) -> Unit) = Column(
    Modifier.fillMaxWidth().padding(horizontal = 12.dp).clip(RoundedCornerShape(16.dp)).background(GRASS).drawBehind {
        val line = Stroke(1.5.dp.toPx())
        val box = Size(size.width * 0.5f, size.height * 0.13f)
        drawLine(CHALK, Offset(0f, size.height / 2), Offset(size.width, size.height / 2), line.width)
        drawCircle(CHALK, size.width * 0.14f, style = line)
        drawRect(CHALK, Offset((size.width - box.width) / 2, 0f), box, style = line)
        drawRect(CHALK, Offset((size.width - box.width) / 2, size.height - box.height), box, style = line)
    }.padding(vertical = 14.dp),
    Arrangement.spacedBy(14.dp),
) {
    for (position in 4 downTo 1) Row(Modifier.fillMaxWidth().padding(horizontal = 4.dp)) {
        eleven.picks.filter { it.player.position == position }.forEach { pick ->
            Spot(pick, cards[pick.player.id], pick.player.id in incoming, Modifier.weight(1f)) { onOpen(pick.player.id) }
        }
    }
}

@Composable
private fun Spot(pick: Pick, card: ScoreCard?, new: Boolean, modifier: Modifier, onClick: () -> Unit) = Column(
    modifier.clip(RoundedCornerShape(10.dp)).clickable(onClick = onClick)
        .then(if (new) Modifier.background(Color(0x33FFFFFF)) else Modifier).padding(2.dp, 4.dp),
    Arrangement.spacedBy(2.dp), Alignment.CenterHorizontally,
) {
    Photo(pick.player, 42.dp)
    Text(
        pick.player.name.substringAfterLast(' '), color = Color.White, style = MaterialTheme.typography.labelMedium,
        maxLines = 1, overflow = TextOverflow.Ellipsis, textAlign = TextAlign.Center,
    )
    val next = card?.fixtures?.firstOrNull()?.fixture
    Text(
        listOfNotNull("${pick.expected}", next?.takeIf { roomy() }?.let { if (it.home) it.opponent.uppercase() else it.opponent.lowercase() }).joinToString(" · "),
        color = Color(0xCCFFFFFF), style = MaterialTheme.typography.labelSmall, maxLines = 1,
    )
}
