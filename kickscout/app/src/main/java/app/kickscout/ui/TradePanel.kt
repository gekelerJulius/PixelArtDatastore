package app.kickscout.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Slider
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.input.OffsetMapping
import androidx.compose.ui.text.input.TransformedText
import androidx.compose.ui.text.input.VisualTransformation
import androidx.compose.ui.unit.dp
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.ui.draw.clip
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import app.kickscout.R
import app.kickscout.data.Candidate
import app.kickscout.data.Listing
import app.kickscout.data.Owned
import app.kickscout.score.BidLimits
import app.kickscout.score.BidModel
import app.kickscout.score.growth
import kotlin.math.roundToInt

/** A trade waiting for the user's yes. Every one of them goes through here. */
private data class Question(val title: String, val text: String, val yes: String, val trade: Trade)

@Composable
fun TradePanel(candidate: Candidate, state: UiState, onTrade: (Trade) -> Unit) {
    var question by remember { mutableStateOf<Question?>(null) }
    Column(
        Modifier.verticalScroll(rememberScrollState()).imePadding().padding(start = 20.dp, end = 20.dp, bottom = 32.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        Row(horizontalArrangement = Arrangement.spacedBy(14.dp), verticalAlignment = Alignment.CenterVertically) {
            Face(candidate, 58.dp)
            Column(Modifier.weight(1f)) {
                Text(candidate.player.name, style = MaterialTheme.typography.titleLarge, fontWeight = FontWeight.Bold, maxLines = 1, overflow = TextOverflow.Ellipsis)
                Text(exactMoney(candidate.player.marketValue), color = quiet, style = MaterialTheme.typography.titleMedium)
            }
        }
        when {
            candidate.owned != null -> Selling(candidate, candidate.owned) { question = it }
            candidate.listing != null && !candidate.listing.ended -> Bidding(candidate, candidate.listing, state) { question = it }
            else -> Notice("No longer on the market", R.drawable.i_storefront)
        }
    }
    question?.let {
        AlertDialog(
            { question = null }, { Button({ question = null; onTrade(it.trade) }) { Text(it.yes) } },
            dismissButton = { TextButton({ question = null }) { Text("Cancel") } },
            title = { Text(it.title) }, text = { Text(it.text) },
        )
    }
}

@Composable
private fun Bidding(candidate: Candidate, listing: Listing, state: UiState, ask: (Question) -> Unit) {
    val player = candidate.player
    val model = state.history?.model.takeIf { listing.seller == null }
    val trend = growth(player.weekChange, player.marketValue)
    var text by rememberSaveable { mutableStateOf("${listing.myOffer ?: listing.price}") }
    val amount = text.toLongOrNull() ?: 0
    val lowest = BidLimits.lowest(player.marketValue)
    val highest = BidLimits.highest(player.marketValue)

    FlowRow(horizontalArrangement = Arrangement.spacedBy(14.dp)) {
        listing.seller?.let { Fact(R.drawable.i_person, it, "Sold by $it") }
        if (listing.price != player.marketValue) Fact(R.drawable.i_sell, money(listing.price), "Asking price ${exactMoney(listing.price)}")
        candidate.card.fairPrice?.let { Fact(R.drawable.i_savings, "worth ${money(it)}", "His points are usually worth about ${money(it)}") }
        listing.expiresAt?.let { TimeLeft(it) }
    }
    AmountField(text, "Your bid") { text = it }

    if (model != null) {
        val chances = remember(model, player.id) { listOf(0.5, 0.8, 0.9).map { it to model.priceFor(it, player.marketValue, trend) } }
        val chance = if (amount in lowest..highest) remember(model, amount) { model.chance(amount, player.marketValue, trend) } else null
        Row(verticalAlignment = Alignment.CenterVertically) {
            Column(Modifier.weight(1f)) {
                Text(
                    chance?.let(::percentage) ?: "–", style = MaterialTheme.typography.displaySmall, fontWeight = FontWeight.Bold,
                    color = scale(((chance ?: 0.0) * 100).roundToInt()),
                )
                Text("chance to win", color = quiet)
            }
            Info("Win chance", evidence(model))
        }
        // From a sure loss to nearly sure; whoever wants to go beyond that types it.
        val top = maxOf(chances.last().second ?: 0, player.marketValue * 12 / 10).coerceAtMost(highest)
        Slider(
            amount.coerceIn(lowest, top).toFloat(), { text = "${(it.toLong() / 10_000 * 10_000).coerceIn(lowest, top)}" },
            Modifier.semantics { contentDescription = "Your bid" }, valueRange = lowest.toFloat()..top.toFloat(),
        )
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            chances.forEach { (chance, price) -> if (price != null) Preset(chance, price, amount == price, Modifier.weight(1f)) { text = "$price" } }
        }
    } else {
        Text(
            when {
                listing.seller != null -> "${listing.seller} decides, so there is no win chance"
                state.history != null -> "Win chance after ${BidModel.ENOUGH} auctions, ${state.history.auctions} so far"
                else -> state.historyNote ?: "Working out the win chance…"
            },
            color = quiet,
        )
    }

    // The money an earlier bid on him already ties up comes back when it is replaced.
    val budget = state.snapshot?.budget
    val left = (budget?.afterBids ?: budget?.budget ?: 0) + (listing.myOffer ?: 0) - amount
    if (left < 0) Problem("${money(left)} if all bids win: no points below zero at kick-off")
    if (amount !in lowest..highest) Problem("${exactMoney(lowest)} to ${exactMoney(highest)}")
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

@Composable
private fun Selling(candidate: Candidate, owned: Owned, ask: (Question) -> Unit) {
    val player = candidate.player
    var text by rememberSaveable { mutableStateOf("${player.marketValue}") }
    val amount = text.toLongOrNull() ?: 0
    val lowest = BidLimits.lowest(player.marketValue)
    owned.profit?.let { Fact(R.drawable.i_savings, signedMoney(it), "${signedMoney(it)} since you bought him", scale(if (it < 0) 0 else 100), MaterialTheme.typography.titleMedium) }
    if (owned.needed) Problem("Needed for a legal line-up")
    owned.offers.forEach { offer ->
        val from = offer.userName.ifEmpty { "Kickbase" }
        Panel(Modifier.fillMaxWidth()) {
            Row(Modifier.padding(bottom = 10.dp), Arrangement.spacedBy(10.dp), Alignment.CenterVertically) {
                Sym(R.drawable.i_mail, null, 24.dp, MaterialTheme.colorScheme.primary)
                Text(from, Modifier.weight(1f), color = quiet, maxLines = 1, overflow = TextOverflow.Ellipsis)
                Text(exactMoney(offer.price), style = MaterialTheme.typography.titleLarge, fontWeight = FontWeight.Bold)
            }
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                BigButton("Accept", R.drawable.i_check, Modifier.weight(1f)) {
                    ask(Question("Sell for ${exactMoney(offer.price)}?", "${player.name} goes to $from. This cannot be undone.", "Sell", Trade.Accept(player.id, offer.id)))
                }
                SideButton(R.drawable.i_close, "Decline") { ask(Question("Decline this offer?", "$from offered ${exactMoney(offer.price)}.", "Decline", Trade.Decline(player.id, offer.id))) }
            }
        }
    }
    if (owned.listed) BigButton("Take off the market", R.drawable.i_close, Modifier.fillMaxWidth(), Look.SOFT) {
        ask(Question("Take him off the market?", "Open offers for ${player.name} are gone then.", "Take off", Trade.Unlist(player.id)))
    } else {
        AmountField(text, "Asking price") { text = it }
        if (amount < lowest) Problem("At least ${exactMoney(lowest)}")
        BigButton("Put on the market", R.drawable.i_storefront, Modifier.fillMaxWidth(), enabled = amount >= lowest) {
            ask(Question("List for ${exactMoney(amount)}?", "The others can then make offers for ${player.name}. You decide whether to accept.", "List", Trade.ListForSale(player.id, amount)))
        }
    }
    BigButton("Sell now · ${money(player.marketValue)}", R.drawable.i_bolt, Modifier.fillMaxWidth(), Look.DANGER) {
        ask(
            Question(
                "Sell to Kickbase now?", "${player.name} leaves your squad at once for his market value, ${exactMoney(player.marketValue)}. This cannot be undone.",
                "Sell now", Trade.QuickSell(player.id),
            ),
        )
    }
}

@Composable
private fun Problem(text: String) = Row(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalAlignment = Alignment.CenterVertically) {
    Sym(R.drawable.i_warning, null, 22.dp, MaterialTheme.colorScheme.error)
    Text(text, color = MaterialTheme.colorScheme.error)
}

/** Sets the bid to what has this chance. */
@Composable
private fun Preset(chance: Double, price: Long, on: Boolean, modifier: Modifier, onClick: () -> Unit) {
    val ink = if (on) MaterialTheme.colorScheme.onPrimary else MaterialTheme.colorScheme.onSecondaryContainer
    Column(
        modifier.clip(RoundedCornerShape(16.dp)).background(if (on) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.secondaryContainer)
            .clickable(role = Role.Button, onClick = onClick).padding(4.dp, 10.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
    ) {
        Text("${(chance * 100).roundToInt()}%", color = ink, style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.Bold)
        Text(money(price), color = ink, style = MaterialTheme.typography.bodyMedium, maxLines = 1)
    }
}

@Composable
private fun AmountField(text: String, label: String, onChange: (String) -> Unit) = OutlinedTextField(
    text, { onChange(it.filter(Char::isDigit).take(10)) }, Modifier.fillMaxWidth(), label = { Text(label) }, prefix = { Text("€") },
    singleLine = true, shape = RoundedCornerShape(16.dp), textStyle = MaterialTheme.typography.titleLarge, visualTransformation = Thousands,
    keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number),
)

/** Shows 1234567 as 1,234,567 while the text itself stays plain digits. */
internal object Thousands : VisualTransformation {
    override fun filter(text: AnnotatedString): TransformedText {
        val digits = text.length
        fun shown(offset: Int) = offset + (1..offset).count { it < digits && (digits - it) % 3 == 0 }
        val out = buildString {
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
