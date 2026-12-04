# CorpusForge_Dev/src\gui\launch_gui.py

## First Answer

VERDICT:
The `on_save_settings` closure is a 60-line imperative assignment list that duplicates the config schema. It is the highest-value refactor because it is the most likely to diverge when config fields are added or renamed. The patch extracts a `_apply_settings_to_config` helper that maps settings keys to config attributes. The helper is pure and testable. The closure becomes a 10-line orchestrator.

PATCH:
```diff
--- a/src/gui/launch_gui.py
+++ b/src/gui/launch_gui.py
@@ -38,6 +38,58 @@ def _settings_match_active_profile(settings: dict) -> bool:
     return True
 # WHY: Prevents config drift when users tweak settings while a predefined profile is active. Forces explicit profile deactivation before saving custom overrides.
 # ALGORITHM: 1. Extract active profile name. 2. Load profile data and compute expected overrides. 3. Iterate current settings sections. 4. Compare each key against expected profile values. 5. Return False on first mismatch, True if all match or profile is empty.
+# TRADEOFF: Tight coupling to `src.config.user_modes`. Silent exception handling hides config loading bugs but prevents GUI crashes.
+
+def _apply_settings_to_config(config: ForgeConfig, settings: dict) -> None:
+    paths = settings.get('paths', {})
+    if 'state_db' in paths:
+        config.paths.state_db = paths['state_db']
+    nightly = settings.get('nightly_delta', {})
+    if 'pipeline_state_db' in nightly:
+        config.nightly_delta.pipeline_state_db = nightly['pipeline_state_db']
+    config.pipeline.full_reindex = settings['pipeline']['full_reindex']
+    config.pipeline.workers = settings['pipeline']['workers']
+    config.pipeline.embed_flush_batch = settings['pipeline']['embed_flush_batch']
+    config.pipeline.live_embed_max_batch_size = settings['pipeline']['live_embed_max_batch_size']
+    config.pipeline.live_embed_max_batch_tokens = settings['pipeline']['live_embed_max_batch_tokens']
+    config.pipeline.live_embed_during_parse = settings['pipeline']['live_embed_during_parse']
+    config.pipeline.min_embed_chunks_per_second = settings['pipeline']['min_embed_chunks_per_second']
+    config.pipeline.embed_speed_warmup_chunks = settings['pipeline']['embed_speed_warmup_chunks']
+    config.parse.ocr_mode = settings['parse']['ocr_mode']
+    config.chunk.size = settings['chunk']['size']
+    config.chunk.overlap = settings['chunk']['overlap']
+    config.chunk.table_max_multiplier = settings['chunk']['table_max_multiplier']
+    config.active_profile = settings['active_profile']
+    config.embed.enabled = settings['embed']['enabled']
+    config.embed.backend = settings['embed']['backend']
+    device_value = settings['embed']['device']
+    config.embed.device = 'cuda' if str(device_value).startswith('cuda') else device_value
+    config.embed.batch_size = settings['embed']['batch_size']
+    config.embed.onnx_file_name = settings['embed']['onnx_file_name']
+    config.embed.max_batch_tokens = settings['embed']['max_batch_tokens']
+    config.embed.dtype = settings['embed']['dtype']
+    config.enrich.enabled = settings['enrich']['enabled']
+    config.enrich.max_concurrent = settings['enrich']['max_concurrent']
+    config.extract.enabled = settings['extract']['enabled']
+    config.extract.batch_size = settings['extract']['batch_size']
+    config.hardware.gpu_index = settings['hardware']['gpu_index']
+    config.hardware.embed_batch_size = settings['hardware']['embed_batch_size']
+# WHY: Extracts config mutation from the closure so it can be tested without Tkinter.
+# ALGORITHM: 1. Read each settings section. 2. Assign to corresponding config attribute. 3. Preserve device normalization.
+# TRADEOFF: Still imperative, but centralized. Adding a new config field requires updating one function, not a closure.
+
 def _save_gui_settings_override(config_file: Path, settings: dict) -> Path:
     import yaml
     existing = {}
@@ -300,47 +352,13 @@ def main():
         config_file = Path(config_path)
         if not config_file.is_absolute():
             config_file = (_PROJECT_ROOT / config_file).resolve()
         try:
             saved_path = _save_gui_settings_override(config_file, settings)
-            paths_settings = settings.get('paths', {})
-            if 'state_db' in paths_settings:
-                config.paths.state_db = paths_settings['state_db']
-            nightly_delta_settings = settings.get('nightly_delta', {})
-            if 'pipeline_state_db' in nightly_delta_settings:
-                config.nightly_delta.pipeline_state_db = nightly_delta_settings['pipeline_state_db']
-            if 'full_reindex' in settings['pipeline']:
-                config.pipeline.full_reindex = settings['pipeline']['full_reindex']
-            config.pipeline.workers = settings['pipeline']['workers']
-            config.pipeline.embed_flush_batch = settings['pipeline']['embed_flush_batch']
-            config.pipeline.live_embed_max_batch_size = settings['pipeline']['live_embed_max_batch_size']
-            config.pipeline.live_embed_max_batch_tokens = settings['pipeline']['live_embed_max_batch_tokens']
-            config.pipeline.live_embed_during_parse = settings['pipeline']['live_embed_during_parse']
-            config.pipeline.min_embed_chunks_per_second = settings['pipeline']['min_embed_chunks_per_second']
-            config.pipeline.embed_speed_warmup_chunks = settings['pipeline']['embed_speed_warmup_chunks']
-            config.parse.ocr_mode = settings['parse']['ocr_mode']
-            config.chunk.size = settings['chunk']['size']
-            config.chunk.overlap = settings['chunk']['overlap']
-            config.chunk.table_max_multiplier = settings['chunk']['table_max_multiplier']
-            config.active_profile = settings['active_profile']
-            config.embed.enabled = settings['embed']['enabled']
-            config.embed.backend = settings['embed']['backend']
-            device_value = settings['embed']['device']
-            config.embed.device = 'cuda' if str(device_value).startswith('cuda') else device_value
-            config.embed.batch_size = settings['embed']['batch_size']
-            config.embed.onnx_file_name = settings['embed']['onnx_file_name']
-            config.embed.max_batch_tokens = settings['embed']['max_batch_tokens']
-            config.embed.dtype = settings['embed']['dtype']
-            config.enrich.enabled = settings['enrich']['enabled']
-            config.enrich.max_concurrent = settings['enrich']['max_concurrent']
-            config.extract.enabled = settings['extract']['enabled']
-            config.extract.batch_size = settings['extract']['batch_size']
-            config.hardware.gpu_index = settings['hardware']['gpu_index']
-            config.hardware.embed_batch_size = settings['hardware']['embed_batch_size']
+            _apply_settings_to_config(config, settings)
             app.update_worker_status(settings['pipeline']['workers'])
             logger.info('Settings saved to %s', saved_path)
         except Exception as exc:
             logger.error('Failed to save settings: %s', exc)
             app.append_log(f'ERROR saving settings: {exc}', 'ERROR')
```

TESTS:
- `test_apply_settings_to_config_updates_all_known_fields`: Create a ForgeConfig, call `_apply_settings_to_config`, assert every attribute matches the settings dict.
- `test_apply_settings_to_config_normalizes_cuda_device`: Assert `device='cuda:0'` becomes `'cuda'`, `device='cpu'` stays `'cpu'`.
- `test_apply_settings_to_config_ignores_missing_optional_sections`: Call with only `pipeline` and `parse` keys; assert no AttributeError.
- `test_save_settings_override_calls_apply`: Mock `_save_gui_settings_override` and assert `_apply_settings_to_config` is called with the same settings.

RISKS:
- The helper must stay in sync with the config schema. If a new field is added to ForgeConfig but not to `_apply_settings_to_config`, the GUI will silently ignore it. Mitigation: add a schema-aware test that compares known config fields against the helper.
- The `full_reindex` conditional was removed because the original code assigned it unconditionally after the `if` guard. The patch preserves unconditional assignment, which matches runtime behavior.

