package app.kickscout.data

import android.content.Context
import android.security.keystore.KeyGenParameterSpec
import android.security.keystore.KeyProperties
import android.util.Base64
import androidx.core.content.edit
import java.security.GeneralSecurityException
import java.security.KeyStore
import javax.crypto.Cipher
import javax.crypto.KeyGenerator
import javax.crypto.SecretKey
import javax.crypto.spec.GCMParameterSpec

/**
 * Keeps the login tokens, encrypted with a key that never leaves the Android Keystore. The password
 * is not stored at all. Written by hand because androidx's EncryptedSharedPreferences is deprecated
 * without a successor.
 */
class KeystoreSessionStore(context: Context) : SessionStore {
    private val prefs = context.getSharedPreferences("session", Context.MODE_PRIVATE)

    override fun load(): Session? = try {
        prefs.getString("s", null)?.let { stored ->
            val bytes = Base64.decode(stored, Base64.NO_WRAP)
            val cipher = Cipher.getInstance(TRANSFORMATION)
            cipher.init(Cipher.DECRYPT_MODE, key(), GCMParameterSpec(128, bytes, 0, IV))
            val (user, token, refresh) = String(cipher.doFinal(bytes, IV, bytes.size - IV)).split('\n')
            Session(token, refresh.ifEmpty { null }, user)
        }
    } catch (_: GeneralSecurityException) {
        null // The key is gone, for example after a restore to another phone: log in again.
    }

    override fun save(session: Session?) {
        if (session == null) return prefs.edit { clear() }
        val cipher = Cipher.getInstance(TRANSFORMATION).apply { init(Cipher.ENCRYPT_MODE, key()) }
        val plain = listOf(session.userId, session.token, session.refreshToken.orEmpty()).joinToString("\n")
        val bytes = cipher.iv + cipher.doFinal(plain.toByteArray())
        prefs.edit { putString("s", Base64.encodeToString(bytes, Base64.NO_WRAP)) }
    }

    private fun key(): SecretKey {
        val keystore = KeyStore.getInstance("AndroidKeyStore").apply { load(null) }
        (keystore.getKey(ALIAS, null) as? SecretKey)?.let { return it }
        val purposes = KeyProperties.PURPOSE_ENCRYPT or KeyProperties.PURPOSE_DECRYPT
        return KeyGenerator.getInstance(KeyProperties.KEY_ALGORITHM_AES, "AndroidKeyStore").run {
            init(
                KeyGenParameterSpec.Builder(ALIAS, purposes)
                    .setBlockModes(KeyProperties.BLOCK_MODE_GCM)
                    .setEncryptionPaddings(KeyProperties.ENCRYPTION_PADDING_NONE).build(),
            )
            generateKey()
        }
    }

    private companion object {
        const val ALIAS = "session"
        const val IV = 12
        const val TRANSFORMATION = "AES/GCM/NoPadding"
    }
}
