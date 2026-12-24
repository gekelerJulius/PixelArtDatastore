package app.kickscout.ui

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
import androidx.compose.material3.AssistChip
import androidx.compose.material3.Button
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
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
        Text(candidate.player.name, style = MaterialTheme.typography.titleLarge)
        when {
            candidate.owned != null -> Selling(candidate, candidate.owned) { question = it }
            candidate.listing != null && !candidate.listing.ended -> Bidding(candidate, candidate.listing, state) { question = it }
            else -> Text("He is no longer on the market.")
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
    val quiet = MaterialTheme.colorScheme.onSurfaceVariant
    val model = state.history?.model.takeIf { listing.seller == null }
    val trend = growth(player.weekChange, player.marketValue)
    var text by rememberSaveable { mutableStateOf("${listing.myOffer ?: listing.price}") }
    val amount = text.toLongOrNull() ?: 0
    val lowest = BidLimits.lowest(player.marketValue)
    val highest = BidLimits.highest(player.marketValue)

    Text(
        "Market value ${exactMoney(player.marketValue)}" +
            (if (listing.price != player.marketValue) " · asking ${exactMoney(listing.price)}" else "") +
            candidate.card.fairPrice?.let { "\nHis points are usually worth about ${money(it)}" }.orEmpty(),
        color = quiet,
    )
    AmountField(text, "Your bid") { text = it }

    if (model != null) {
        val chances = remember(model, player.id) { listOf(0.5, 0.8, 0.9).map { it to model.priceFor(it, player.marketValue, trend) } }
        FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            chances.forEach { (chance, price) ->
                if (price != null) AssistChip({ text = "$price" }, { Text("${(chance * 100).roundToInt()}%: ${money(price)}") })
            }
        }
        if (amount in lowest..highest) {
            val chance = remember(model, amount) { model.chance(amount, player.marketValue, trend) }
            Text("About ${percentage(chance)} chance to win", style = MaterialTheme.typography.titleMedium)
        }
        // From a sure loss to nearly sure; whoever wants to go beyond that types it.
        val top = maxOf(chances.last().second ?: 0, player.marketValue * 12 / 10).coerceAtMost(highest)
        Slider(
            amount.coerceIn(lowest, top).toFloat(), { text = "${(it.toLong() / 10_000 * 10_000).coerceIn(lowest, top)}" },
            Modifier.semantics { contentDescription = "Your bid" }, valueRange = lowest.toFloat()..top.toFloat(),
        )
        Text(evidence(model), style = MaterialTheme.typography.bodySmall, color = quiet)
    } else {
        Text(
            when {
                listing.seller != null -> "${listing.seller} decides whether to accept, so there is no win chance to work out."
                state.history != null -> "No win chance yet: that takes ${BidModel.ENOUGH} auctions won by others, and your league has ${state.history.auctions} on record."
                else -> state.historyNote ?: "The win chance appears once the past transfers are read."
            },
            style = MaterialTheme.typography.bodySmall, color = quiet,
        )
    }

    // The money an earlier bid on him already ties up comes back when it is replaced.
    val budget = state.snapshot?.budget
    val left = (budget?.afterBids ?: budget?.budget ?: 0) + (listing.myOffer ?: 0) - amount
    if (left < 0) {
        Text(
            "If all your bids win you are at ${money(left)}. Below zero at kick-off, your team scores no points.",
            color = MaterialTheme.colorScheme.error,
        )
    }
    if (amount !in lowest..highest) Text("Kickbase takes bids from ${exactMoney(lowest)} to ${exactMoney(highest)}.", color = MaterialTheme.colorScheme.error)
    Button(
        {
            ask(
                Question(
                    "Bid ${exactMoney(amount)}?",
                    if (listing.seller == null) "If yours is the highest bid when the listing ends, ${player.name} is yours and the money is gone."
                    else "If ${listing.seller} accepts, ${player.name} is yours and the money is gone.",
                    "Place bid", Trade.Bid(player.id, amount),
                ),
            )
        },
        Modifier.fillMaxWidth(), enabled = amount in lowest..highest && amount != listing.myOffer && !state.trading,
    ) { Text(if (listing.myOffer == null) "Place bid" else "Change bid") }
    if (listing.myOfferId != null) OutlinedButton(
        { ask(Question("Withdraw your bid?", "Your bid on ${player.name} is removed.", "Withdraw", Trade.WithdrawBid(player.id, listing.myOfferId))) },
        Modifier.fillMaxWidth(), enabled = !state.trading,
    ) { Text("Withdraw bid") }
}

@Composable
private fun Selling(candidate: Candidate, owned: Owned, ask: (Question) -> Unit) {
    val player = candidate.player
    var text by rememberSaveable { mutableStateOf("${player.marketValue}") }
    val amount = text.toLongOrNull() ?: 0
    val lowest = BidLimits.lowest(player.marketValue)
    Text(
        "Market value ${exactMoney(player.marketValue)}" + owned.profit?.let { " · ${signedMoney(it)} since you bought him" }.orEmpty(),
        color = MaterialTheme.colorScheme.onSurfaceVariant,
    )
    if (owned.needed) Text("Without him you cannot field a legal line-up.", color = MaterialTheme.colorScheme.error)
    owned.offers.forEach { offer ->
        val from = offer.userName.ifEmpty { "Kickbase" }
        Row(verticalAlignment = Alignment.CenterVertically) {
            Column(Modifier.weight(1f)) {
                Text(exactMoney(offer.price), style = MaterialTheme.typography.titleMedium)
                Text("from $from", color = MaterialTheme.colorScheme.onSurfaceVariant)
            }
            TextButton({ ask(Question("Decline this offer?", "$from offered ${exactMoney(offer.price)}.", "Decline", Trade.Decline(player.id, offer.id))) }) { Text("Decline") }
            Button({
                ask(Question("Sell for ${exactMoney(offer.price)}?", "${player.name} goes to $from. This cannot be undone.", "Sell", Trade.Accept(player.id, offer.id)))
            }) { Text("Accept") }
        }
    }
    if (owned.listed) {
        Text("He is on the transfer market.")
        OutlinedButton({ ask(Question("Take him off the market?", "Open offers for ${player.name} are gone then.", "Take off", Trade.Unlist(player.id))) }, Modifier.fillMaxWidth()) {
            Text("Take off the market")
        }
    } else {
        AmountField(text, "Asking price") { text = it }
        if (amount < lowest) Text("Kickbase asks for at least ${exactMoney(lowest)}.", color = MaterialTheme.colorScheme.error)
        Button(
            { ask(Question("List for ${exactMoney(amount)}?", "The others can then make offers for ${player.name}. You decide whether to accept.", "List", Trade.ListForSale(player.id, amount))) },
            Modifier.fillMaxWidth(), enabled = amount >= lowest,
        ) { Text("Put on the market") }
    }
    HorizontalDivider()
    OutlinedButton(
        {
            ask(
                Question(
                    "Sell to Kickbase now?",
                    "${player.name} leaves your squad at once for his market value, ${exactMoney(player.marketValue)}. This cannot be undone.",
                    "Sell now", Trade.QuickSell(player.id),
                ),
            )
        },
        Modifier.fillMaxWidth(),
    ) { Text("Sell to Kickbase now for ${money(player.marketValue)}", color = MaterialTheme.colorScheme.error) }
}

@Composable
private fun AmountField(text: String, label: String, onChange: (String) -> Unit) = OutlinedTextField(
    text, { onChange(it.filter(Char::isDigit).take(10)) }, Modifier.fillMaxWidth(), label = { Text(label) }, prefix = { Text("€") },
    singleLine = true, visualTransformation = Thousands,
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
