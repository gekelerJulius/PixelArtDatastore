package app.kickscout.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicText
import androidx.compose.foundation.text.TextAutoSize
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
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
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import app.kickscout.R
import app.kickscout.data.Snapshot
import app.kickscout.data.gain
import app.kickscout.data.lineupChange
import app.kickscout.score.Eleven
import app.kickscout.score.Pick
import app.kickscout.score.ScoreCard

@Composable
internal fun Team(state: UiState, snapshot: Snapshot, onOpen: (String) -> Unit, onTrade: (Trade) -> Unit) {
    var page by rememberSaveable { mutableIntStateOf(0) }
    Column(Modifier.fillMaxSize()) {
        Segments(listOf(R.drawable.i_groups to "Line-up", R.drawable.i_sell to "Sell"), page, Modifier.padding(vertical = 4.dp)) { page = it }
        if (page == 0) Lineup(state, snapshot, onOpen, onTrade) else LazyColumn(Modifier.fillMaxSize(), contentPadding = PaddingValues(top = 8.dp, bottom = 24.dp)) {
            if (snapshot.sell.isEmpty()) item { Notice("No players yet", R.drawable.i_groups) }
            players(snapshot.sell, selling = true, onOpen = onOpen)
        }
    }
}

@Composable
private fun Lineup(state: UiState, snapshot: Snapshot, onOpen: (String) -> Unit, onTrade: (Trade) -> Unit) {
    val eleven = snapshot.eleven ?: return Notice("Too few players for a line-up", R.drawable.i_groups)
    val cards = snapshot.sell.associate { it.player.id to it.card }
    val change = remember(snapshot) { snapshot.lineupChange() } ?: return
    val incoming = change.incoming.map { it.player.id }.toSet()
    var asking by remember { mutableStateOf(false) }
    Column(Modifier.fillMaxSize()) {
        LazyColumn(Modifier.weight(1f), contentPadding = PaddingValues(top = 8.dp, bottom = 24.dp)) {
            item { Pitch(eleven, cards, incoming, onOpen) }
            item {
                Stats(
                    listOf(
                        Stat(eleven.formation, "Shape"), Stat("${eleven.expected}", "Points"),
                        if (incoming.isEmpty()) Stat("Set", "In Kickbase", tint = gain(true)) else Stat("+${change.gain}", "Better", tint = gain(true)),
                    ),
                    Modifier.padding(top = 12.dp),
                )
            }
            if (eleven.bench.isNotEmpty()) item { Heading("Bench", "Expected points are his average, times his chance to start, adjusted for the next opponent.") }
            itemsIndexed(eleven.bench, key = { _, it -> it.player.id }) { i, pick ->
                Slice(i, eleven.bench.size, { onOpen(pick.player.id) }, 64.dp) {
                    Photo(pick.player, 36.dp)
                    Column(Modifier.weight(1f)) {
                        Text(pick.player.name, style = MaterialTheme.typography.titleMedium, maxLines = 1, overflow = TextOverflow.Ellipsis)
                        val next = cards[pick.player.id]?.fixtures?.firstOrNull()?.fixture
                        Text(listOfNotNull(POSITIONS[pick.player.position], next?.let { "${if (it.home) "vs" else "at"} ${it.opponent}" }).joinToString(" · "), color = quiet)
                    }
                    Text("${pick.expected}", style = MaterialTheme.typography.titleMedium)
                }
            }
        }
        // Always in reach: it is what this page is for.
        if (incoming.isNotEmpty()) BigButton(
            if (state.trading) "Sending…" else "Save line-up", R.drawable.i_check, Modifier.fillMaxWidth().padding(EDGE, 8.dp), enabled = state.fresh && !state.trading,
        ) { asking = true }
    }
    if (asking) Confirm(
        "Replace your line-up?",
        "In: ${change.incoming.joinToString { it.player.name }}" + if (change.outgoing.isEmpty()) "" else "\n\nOut: ${change.outgoing.joinToString { it.player.name }}",
        "Save", { asking = false },
    ) { onTrade(Trade.SetLineup(eleven.formation, eleven.picks.map { it.player.id })) }
}

private val CHALK = Color(0x2EFFFFFF)

/** Forwards on top. The grass is dark in both themes, so everything on it is white. */
@Composable
private fun Pitch(eleven: Eleven, cards: Map<String, ScoreCard>, incoming: Set<String>, onOpen: (String) -> Unit) = Column(
    Modifier.padding(horizontal = EDGE).fillMaxWidth().clip(RoundedCornerShape(24.dp)).background(PITCH).drawBehind {
        val line = Stroke(1.5.dp.toPx())
        // Deep enough for the goalkeeper to stand in; only its edge shows at the other end.
        val box = Size(size.width * 0.5f, size.height * 0.24f)
        val radius = CornerRadius(4.dp.toPx())
        drawLine(CHALK, Offset(0f, size.height / 2), Offset(size.width, size.height / 2), line.width)
        drawCircle(CHALK, size.width * 0.13f, style = line)
        drawRoundRect(CHALK, Offset((size.width - box.width) / 2, -box.height * 0.82f), box, radius, line)
        drawRoundRect(CHALK, Offset((size.width - box.width) / 2, size.height - box.height + radius.y), box, radius, line)
    }.padding(6.dp, 16.dp),
    Arrangement.spacedBy(12.dp),
) {
    for (position in 4 downTo 1) Row(Modifier.fillMaxWidth()) {
        eleven.picks.filter { it.player.position == position }.forEach { pick ->
            Spot(pick, cards[pick.player.id], pick.player.id in incoming, Modifier.weight(1f)) { onOpen(pick.player.id) }
        }
    }
}

/** A white ring and a plus: he is not in the line-up set in Kickbase yet. */
@Composable
private fun Spot(pick: Pick, card: ScoreCard?, new: Boolean, modifier: Modifier, onClick: () -> Unit) {
    val next = card?.fixtures?.firstOrNull()?.fixture
    Column(
        modifier.clip(RoundedCornerShape(12.dp)).clickable(onClick = onClick).padding(2.dp, 4.dp).clearAndSetSemantics {
            contentDescription = "${pick.player.name}, ${pick.expected} points expected" + (next?.let { " against ${it.opponent}" }.orEmpty()) + if (new) ", new" else ""
        },
        Arrangement.spacedBy(1.dp), Alignment.CenterHorizontally,
    ) {
        Box {
            Box(if (new) Modifier.border(2.dp, Color.White, CircleShape).padding(4.dp) else Modifier.padding(4.dp)) { Photo(pick.player, 46.dp) }
            if (new) Box(Modifier.align(Alignment.BottomEnd).size(20.dp).background(Color.White, CircleShape), Alignment.Center) {
                Text("+", color = Color(0xFF0A4730), style = MaterialTheme.typography.titleSmall)
            }
        }
        // Long names get smaller before they are cut.
        BasicText(
            pick.player.name.substringAfterLast(' '), Modifier.padding(top = 2.dp), MaterialTheme.typography.titleSmall.copy(Color.White, textAlign = TextAlign.Center),
            maxLines = 1, overflow = TextOverflow.Ellipsis, autoSize = TextAutoSize.StepBased(9.sp, MaterialTheme.typography.titleSmall.fontSize, 0.5.sp),
        )
        Text(
            listOfNotNull("${pick.expected}", next?.takeIf { roomy() }?.opponent).joinToString(" · "),
            color = Color(0xCCFFFFFF), style = MaterialTheme.typography.labelMedium, maxLines = 1,
        )
    }
}
