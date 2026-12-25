package app.kickscout.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.text.BasicText
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.text.TextAutoSize
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.shadow
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.input.OffsetMapping
import androidx.compose.ui.text.input.TransformedText
import androidx.compose.ui.text.input.VisualTransformation
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import app.kickscout.R
import app.kickscout.data.Candidate
import app.kickscout.data.Listing
import app.kickscout.data.Owned
import app.kickscout.data.ended
import app.kickscout.data.gain
import app.kickscout.data.priceFor
import app.kickscout.score.BidLimits
import app.kickscout.score.BidModel
import app.kickscout.score.growth
import kotlin.math.abs
import kotlin.math.roundToInt

/** A trade waiting for the user's yes. Every one of them goes through here. */
private data class Question(val title: String, val text: String, val yes: String, val trade: Trade, val danger: Boolean = false)

@Composable
fun TradePanel(candidate: Candidate, state: UiState, onTrade: (Trade) -> Unit) {
    var question by remember { mutableStateOf<Question?>(null) }
    Column(
        Modifier.verticalScroll(rememberScrollState()).imePadding().padding(start = 20.dp, end = 20.dp, bottom = 24.dp),
        verticalArrangement = Arrangement.spacedBy(16.dp),
    ) {
        Row(horizontalArrangement = Arrangement.spacedBy(12.dp), verticalAlignment = Alignment.CenterVertically) {
            Face(candidate, 48.dp)
            Column(Modifier.weight(1f), Arrangement.spacedBy(2.dp)) {
                Text(candidate.player.name, style = MaterialTheme.typography.titleLarge, maxLines = 1, overflow = TextOverflow.Ellipsis)
                Text("Value ${exactMoney(candidate.player.marketValue)}", color = quiet)
            }
            candidate.listing?.expiresAt?.let { TimeLeft(it) }
        }
        when {
            candidate.owned != null -> Selling(candidate, candidate.owned) { question = it }
            candidate.listing != null && !candidate.listing.ended -> Bidding(candidate, candidate.listing, state) { question = it }
            else -> Notice("No longer on the market", R.drawable.i_storefront)
        }
    }
    question?.let { Confirm(it.title, it.text, it.yes, { question = null }, it.danger) { onTrade(it.trade) } }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun Bidding(candidate: Candidate, listing: Listing, state: UiState, ask: (Question) -> Unit) {
    val player = candidate.player
    val model = state.history?.model.takeIf { listing.seller == null }
    val trend = growth(player.weekChange, player.marketValue)
    var text by rememberSaveable { mutableStateOf("${listing.myOffer ?: listing.price}") }
    val amount = text.toLongOrNull() ?: 0
    val lowest = BidLimits.lowest(player.marketValue)
    val highest = BidLimits.highest(player.marketValue)

    Panel(Modifier.fillMaxWidth()) {
        AmountField(text, "Your bid") { text = it }
        if (model != null) {
            val chances = remember(model, player.id) { listOf(0.5, 0.8, 0.9).map { it to model.priceFor(it, player.marketValue, trend) } }
            val chance = if (amount in lowest..highest) remember(model, amount) { model.chance(amount, player.marketValue, trend) } else null
            Row(Modifier.fillMaxWidth().padding(top = 4.dp), Arrangement.Center, Alignment.CenterVertically) {
                Box(Modifier.size(10.dp).background(scale(((chance ?: 0.0) * 100).roundToInt()), CircleShape))
                val style = MaterialTheme.typography.titleMedium
                BasicText(
                    "${chance?.let(::percentage) ?: "–"} chance to win", Modifier.weight(1f, fill = false).padding(start = 8.dp),
                    style.copy(MaterialTheme.colorScheme.onSurface), maxLines = 1, autoSize = TextAutoSize.StepBased(9.sp, style.fontSize, 0.5.sp),
                )
                Info("Win chance", evidence(model))
            }
            // From a sure loss to nearly sure; whoever wants to go beyond that types it.
            val top = maxOf(chances.last().second ?: 0, player.marketValue * 12 / 10).coerceAtMost(highest)
            Slider(
                amount.coerceIn(lowest, top).toFloat(), { text = "${(it.toLong() / 10_000 * 10_000).coerceIn(lowest, top)}" },
                Modifier.semantics { contentDescription = "Your bid" }, valueRange = lowest.toFloat()..top.toFloat(),
                thumb = { Box(Modifier.size(24.dp).shadow(2.dp, CircleShape).background(MaterialTheme.colorScheme.primary, CircleShape)) },
                track = {
                    SliderDefaults.Track(
                        it, Modifier.height(6.dp), colors = SliderDefaults.colors(inactiveTrackColor = MaterialTheme.colorScheme.surfaceContainerHighest),
                        drawStopIndicator = null, thumbTrackGapSize = 0.dp,
                    )
                },
            )
            Row(Modifier.padding(top = 8.dp), Arrangement.spacedBy(8.dp)) {
                chances.forEach { (chance, price) -> if (price != null) Preset(chance, price, amount == price, Modifier.weight(1f)) { text = "$price" } }
            }
        } else Text(
            when {
                listing.seller != null -> "${listing.seller} decides, so there is no win chance"
                state.history != null -> "Win chance after ${BidModel.ENOUGH} auctions, ${state.history.auctions} so far"
                else -> state.historyNote ?: "Working out the win chance…"
            },
            Modifier.fillMaxWidth().padding(top = 8.dp), color = quiet, textAlign = TextAlign.Center,
        )
    }

    // The money an earlier bid on him already ties up comes back when it is replaced.
    val budget = state.snapshot?.budget
    val left = (budget?.afterBids ?: budget?.budget ?: 0) + (listing.myOffer ?: 0) - amount
    Column {
        if (listing.price != player.marketValue) Entry("Asking price", exactMoney(listing.price))
        candidate.card.fairPrice?.let { Entry("Worth for his points", money(it)) }
        Entry("Left if all bids win", money(left), if (left < 0) MaterialTheme.colorScheme.error else MaterialTheme.colorScheme.onSurface)
    }
    if (amount !in lowest..highest) Problem("${exactMoney(lowest)} to ${exactMoney(highest)}")
    else if (left < 0) Problem("Below zero at kick-off you get no points")
    BigButton(
        if (listing.myOffer == null) "Place bid" else "Change bid", R.drawable.i_gavel, Modifier.fillMaxWidth(),
        enabled = amount in lowest..highest && amount != listing.myOffer && !state.trading, onClick = {
            ask(
                Question(
                    "Bid ${exactMoney(amount)}?",
                    if (listing.seller == null) "If yours is the highest bid when the listing ends, ${player.name} is yours and the money is gone."
                    else "If ${listing.seller} accepts, ${player.name} is yours and the money is gone.",
                    "Place bid", Trade.Bid(player.id, amount),
                ),
            )
        },
    )
    if (listing.myOfferId != null) BigButton(
        "Withdraw", R.drawable.i_close, Modifier.fillMaxWidth(), Look.SOFT, !state.trading,
        { ask(Question("Withdraw your bid?", "Your bid on ${player.name} is removed.", "Withdraw", Trade.WithdrawBid(player.id, listing.myOfferId))) },
    )
}

/** What it is on the left, how much on the right. */
@Composable
private fun Entry(label: String, value: String, colour: Color = MaterialTheme.colorScheme.onSurface) = Row(Modifier.fillMaxWidth().padding(4.dp, 5.dp), verticalAlignment = Alignment.CenterVertically) {
    Text(label, Modifier.weight(1f), color = quiet)
    Text(value, color = colour, style = MaterialTheme.typography.titleSmall)
}

@Composable
private fun Selling(candidate: Candidate, owned: Owned, ask: (Question) -> Unit) {
    val player = candidate.player
    var text by rememberSaveable { mutableStateOf("${player.marketValue}") }
    val amount = text.toLongOrNull() ?: 0
    val lowest = BidLimits.lowest(player.marketValue)
    if (owned.needed) Problem("Needed for a legal line-up")
    owned.offers.forEach { offer ->
        val from = offer.userName.ifEmpty { "Kickbase" }
        Panel(Modifier.fillMaxWidth()) {
            Text("Offer from $from", color = quiet, style = MaterialTheme.typography.labelLarge, maxLines = 1, overflow = TextOverflow.Ellipsis)
            Text(exactMoney(offer.price), style = MaterialTheme.typography.headlineLarge)
            val over = offer.price - player.marketValue
            Text("${money(abs(over))} ${if (over >= 0) "over" else "under"} value", color = gain(over >= 0), style = MaterialTheme.typography.labelLarge)
            Row(Modifier.padding(top = 16.dp), Arrangement.spacedBy(8.dp)) {
                BigButton("Decline", null, Modifier.weight(1f), Look.SOFT) { ask(Question("Decline this offer?", "$from offered ${exactMoney(offer.price)}.", "Decline", Trade.Decline(player.id, offer.id))) }
                BigButton("Accept", null, Modifier.weight(1f)) {
                    ask(Question("Sell for ${exactMoney(offer.price)}?", "${player.name} goes to $from. This cannot be undone.", "Sell", Trade.Accept(player.id, offer.id)))
                }
            }
        }
    }
    if (owned.listed) BigButton("Take off the market", R.drawable.i_close, Modifier.fillMaxWidth(), Look.SOFT) {
        ask(Question("Take him off the market?", "Open offers for ${player.name} are gone then.", "Take off", Trade.Unlist(player.id)))
    } else Panel(Modifier.fillMaxWidth()) {
        AmountField(text, "Asking price") { text = it }
        if (amount < lowest) Problem("At least ${exactMoney(lowest)}", Modifier.padding(top = 8.dp))
        BigButton("Put on the market", R.drawable.i_storefront, Modifier.fillMaxWidth().padding(top = 12.dp), if (owned.offers.isEmpty()) Look.MAIN else Look.SOFT, amount >= lowest) {
            ask(Question("List for ${exactMoney(amount)}?", "The others can then make offers for ${player.name}. You decide whether to accept.", "List", Trade.ListForSale(player.id, amount)))
        }
    }
    BigButton("Sell now · ${money(player.marketValue)}", R.drawable.i_bolt, Modifier.fillMaxWidth(), Look.DANGER) {
        ask(
            Question(
                "Sell to Kickbase now?", "${player.name} leaves your squad at once for his market value, ${exactMoney(player.marketValue)}. This cannot be undone.",
                "Sell now", Trade.QuickSell(player.id), danger = true,
            ),
        )
    }
}

/** Sets the bid to what has this chance. */
@Composable
private fun Preset(chance: Double, price: Long, on: Boolean, modifier: Modifier, onClick: () -> Unit) = Column(
    modifier.clip(MaterialTheme.shapes.medium).background(if (on) MaterialTheme.colorScheme.secondaryContainer else MaterialTheme.colorScheme.surfaceContainerHigh)
        .clickable(role = Role.Button, onClick = onClick).padding(4.dp, 10.dp),
    horizontalAlignment = Alignment.CenterHorizontally,
) {
    val ink = if (on) MaterialTheme.colorScheme.onSecondaryContainer else MaterialTheme.colorScheme.onSurface
    Text("${(chance * 100).roundToInt()}%", color = ink, style = MaterialTheme.typography.titleMedium)
    Text(money(price), color = if (on) ink else quiet, style = MaterialTheme.typography.labelMedium, maxLines = 1)
}

/** The amount as the largest thing on the sheet, edited in place. */
@Composable
private fun AmountField(text: String, label: String, onChange: (String) -> Unit) = Column(Modifier.fillMaxWidth(), horizontalAlignment = Alignment.CenterHorizontally) {
    Text(label, color = quiet, style = MaterialTheme.typography.labelLarge)
    BasicTextField(
        text, { onChange(it.filter(Char::isDigit).take(10)) }, Modifier.fillMaxWidth().semantics { contentDescription = label }, singleLine = true,
        // Shrinks with the user's text size taken out: ten digits have to fit on every phone.
        textStyle = MaterialTheme.typography.displaySmall.copy(MaterialTheme.colorScheme.onSurface, with(LocalDensity.current) { 34.dp.toSp() }, textAlign = TextAlign.Center),
        keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number), visualTransformation = Thousands, cursorBrush = SolidColor(MaterialTheme.colorScheme.primary),
    )
}

/** Shows 1234567 as €1,234,567 while the text itself stays plain digits. */
internal object Thousands : VisualTransformation {
    override fun filter(text: AnnotatedString): TransformedText {
        val digits = text.length
        fun shown(offset: Int) = 1 + offset + (1..offset).count { it < digits && (digits - it) % 3 == 0 }
        val out = buildString {
            append('€')
            text.forEachIndexed { i, c ->
                append(c)
                if (i + 1 < digits && (digits - i - 1) % 3 == 0) append(',')
            }
        }
        return TransformedText(
            AnnotatedString(out),
            object : OffsetMapping {
                override fun originalToTransformed(offset: Int) = shown(offset)
                override fun transformedToOriginal(offset: Int) = (0..digits).first { shown(it) >= offset }
            },
        )
    }
}

/** No "100%": somebody can always bid more. */
private fun percentage(chance: Double) = "${(chance * 100).roundToInt().coerceIn(1, 97)}%"

private fun evidence(model: BidModel): String =
    "Learned from ${model.auctions} auctions other managers won in your league. Players nobody else wants are missing from that, so the real chance is often a little higher." +
        model.replay?.let { " Check on the last ${it.auctions}: bids at its 80% price would have won ${it.wonAt80}, at its 50% price ${it.wonAt50}." }.orEmpty()
