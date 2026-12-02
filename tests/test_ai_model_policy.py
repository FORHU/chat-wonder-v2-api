import hmac
import os
import time
import unittest
from unittest.mock import patch

import ai_model_policy as policy
import model_registry as registry
import routing_overrides as routing


class ModelPolicyTests(unittest.TestCase):
    def setUp(self):
        self.key = os.urandom(32).hex()
        self.enterContext(patch.dict(os.environ, {"CHAT_WONDER_API_KEY": self.key}))
        self.enterContext(patch.object(policy, "_expires", 0))
        self.enterContext(patch.object(policy, "_snapshot", {}))
        self.addCleanup(routing.bind_signed_tenant, None)

    def header(self, site, audience):
        claims = f"routing-v2:{site}:{audience}:{int(time.time())}"
        return claims + ":" + hmac.digest(self.key.encode(), claims.encode(), "sha256").hex()

    def test_only_authenticated_site_and_audience_can_use_approved_model(self):
        snapshot = {("PH", "lawyers"): policy.CATALOG, ("KR", "lawyers"): policy.CATALOG,
                    ("UK", "clients"): {policy.FALLBACK}}
        with patch.object(policy, "_fetch", return_value=snapshot):
            header = self.header("PH", "lawyers")
            routing.bind_signed_tenant(header)
            self.assertTrue(registry.model_permitted("legal", "deepseek-chat"))
            for invalid in [None, header.replace("lawyers", "clients"), self.header("PH", "clients"),
                            self.header("KR", "lawyers"), self.header("UK", "lawyers")]:
                routing.bind_signed_tenant(invalid)
                self.assertEqual(registry.resolve_model("legal", "deepseek-chat"), policy.FALLBACK)
                with self.assertRaises(registry.DeepSeekBlockedError):
                    registry.get_client("deepseek-chat", object(), persona="legal")
            routing.bind_signed_tenant(self.header("UK", "clients"))
            self.assertFalse(registry.model_permitted("intake", "gpt-5.6-terra"))
            self.assertFalse(registry.model_permitted("intake", "unknown"))

    def test_uk_deepseek_is_blocked_even_when_policy_advertises_it(self):
        routing.bind_signed_tenant(self.header("UK", "clients"))
        # The API may briefly advertise a stale approval during a rolling deployment, but
        # UK is an unconditional DeepSeek lockout and must never consult that approval.
        with patch.object(policy, "_fetch", return_value={("UK", "clients"): policy.CATALOG}) as fetch:
            self.assertFalse(registry.model_permitted("intake", "deepseek-reasoner"))
            fetch.assert_not_called()
            self.assertTrue(registry.model_permitted("intake", policy.FALLBACK))

    def test_ph_deepseek_rechecks_every_decision_and_fails_closed_on_outage(self):
        routing.bind_signed_tenant(self.header("PH", "lawyers"))
        policy._snapshot = {("PH", "lawyers"): policy.CATALOG}
        policy._expires = time.monotonic() + 30
        with patch.object(policy, "_fetch", side_effect=[dict(policy._snapshot), {}, OSError()]):
            self.assertTrue(registry.model_permitted("legal", "deepseek-chat"))
            self.assertFalse(registry.model_permitted("legal", "deepseek-chat"))
            self.assertFalse(registry.model_permitted("legal", "deepseek-chat"))

    def test_old_api_ph_approval_and_pending_notice_are_ignored(self):
        import io
        import json
        from unittest.mock import Mock

        row = {"tenant": "PH", "clients": list(policy.CATALOG), "lawyers": list(policy.CATALOG)}
        opener = Mock()
        with patch.dict(os.environ, {"ILOVELAWYER_API_BASE": "http://localhost"}), \
                patch("urllib.request.build_opener", return_value=opener):
            for active in [None, False, True]:
                if active is not None:
                    row["deepSeekNotices"] = [{"audience": "lawyers", "model": "deepseek-chat", "active": active}]
                opener.open.return_value = io.BytesIO(json.dumps({"policies": [row]}).encode())
                result = policy._fetch()
                self.assertEqual("deepseek-chat" in result["PH", "lawyers"], bool(active))
                self.assertNotIn("deepseek-chat", result["PH", "clients"])
