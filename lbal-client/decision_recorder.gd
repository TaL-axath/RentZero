extends Reference
# Local decision journal. Transitions are observations, never correctness labels.
var owner = null
var path = ""
var session_id = ""
var baseline = {}
var before = {}
var advice = {}
var advice_visible = false
var decision_id = 0
var last_watch = {}
var outcome_written = false
var write_error = false

func setup(advisor):
	owner = advisor
	new_session("client_start")

func new_session(reason):
	session_id = str(OS.get_unix_time()) + "-" + str(OS.get_ticks_msec())
	var folder = owner.app_dir.plus_file("records-test" if owner.test_mode else "records")
	Directory.new().make_dir_recursive(folder)
	path = folder.plus_file(session_id + ".jsonl")
	baseline = {}
	before = {}
	advice = {}
	outcome_written = false
	write_row({"kind":"session_start","reason":reason,"schema_version":1,"model_sha256":owner.expected_sha,"test":owner.test_mode,"quality_label":null})

func write_row(row):
	row["session_id"] = session_id
	row["unix_time"] = OS.get_unix_time()
	row["monotonic_ms"] = OS.get_ticks_msec()
	var file = File.new()
	var exists = file.file_exists(path)
	var error = file.open(path,File.READ_WRITE if exists else File.WRITE)
	if error != OK:
		write_error = true
		push_error("RentZero decision journal write failed: " + str(error))
		return
	file.seek_end()
	file.store_line(to_json(row))
	file.close()

func watch():
	if not owner.live_node(owner.main): return {}
	var main = owner.main
	var pop = main.get_node("Pop-up Sprite/Pop-up")
	var reels = main.get_node("Reels")
	var items = []
	for item in main.get_node("Items").items:
		if owner.live_node(item) and not item.destroyed:
			items.append({"type":item.type,"count":item.item_count,"disabled":item.disabled})
	var symbols = []
	for reel in reels.reels:
		for icon in reel.icons:
			if owner.live_node(icon) and not icon.destroyed and not icon.removed and icon.type != "empty":
				symbols.append({"type":icon.type,"native_id":str(icon.get_instance_id())})
		for kind in reel.icon_types_to_be_added: symbols.append({"type":kind,"native_id":"pending"})
	var board = []
	for row in reels.displayed_icons:
		for icon in row:
			var value = owner.symbol_record(icon) if owner.live_node(icon) else {}
			value.erase("native_id")
			value.erase("times_displayed")
			value.erase("times_coins_given")
			board.append(to_json(value))
	return {"main_id":str(main.get_instance_id()),"title":main.get_node("Title").visible,"phase":pop.emails[0].type if pop.emails.size() else "spin","board_kind":owner.current_board_kind(pop),"spins":pop.spins,"rent_paid":pop.times_rent_paid,"spinning":reels.spinning,"items":items,"symbols":symbols,"board":board,"rerolls":pop.reroll_tokens,"removals":pop.removal_tokens,"sme":pop.sme_this_spin.duplicate(),"respun":pop.respun_reel,"respun_essence":pop.respun_essence_reel}

func observe(snap):
	# Capture even decisions completed before inference returns.
	if baseline.empty() or to_json(baseline) != to_json(snap):
		if not baseline.empty():
			var draft = baseline.phase in ["add_tile","add_tile_prompt","add_item","add_item_prompt"]
			if (draft and (baseline.phase != snap.phase or to_json(baseline.cards) != to_json(snap.cards))) or baseline.popup.spins != snap.popup.spins or baseline.popup.times_rent_paid != snap.popup.times_rent_paid:
				emit_action(null,"decision_boundary_without_unique_action",watch())
		baseline = snap.duplicate(true)
		before = watch()
		advice = {}
		advice_visible = false

func arm(snap, response):
	observe(snap)
	advice = response.duplicate(true)
	advice_visible = owner.hints_enabled

func count_types(values, stacked = false):
	var result = {}
	for value in values: result[value.type] = result.get(value.type,0) + (int(value.get("count",1)) if stacked else 1)
	return result

func emit_action(action, reason, now):
	decision_id += 1
	var probability = null
	var model_action = null
	var legal = false
	if not advice.get("actions",[]).empty(): model_action = advice.actions[0].action
	for row in advice.get("actions",[]):
		if row.action == action:
			probability = row.probability
			legal = true
	var known = action != null
	write_row({"kind":"decision","decision_id":decision_id,"snapshot":baseline,"model":advice,"actual_action":action,"identification":reason,"identified":known,"in_policy_action_set":legal,"candidate_for_sft":known and legal,"quality_label":null,"advice_visible":advice_visible and owner.hints_enabled,"model_action":model_action,"actual_probability":probability,"disagreement":action != model_action if known and model_action != null else null,"transition":{"before":before,"after":now}})
	if known and str(action).begins_with("toggle:"):
		var index = int(action.split(":")[1])
		if index < baseline.items.size(): owner.control_toggles.append(baseline.items[index].type)
	else:
		owner.control_toggles.clear()
	baseline = {}
	before = {}
	advice = {}

func tick():
	var now = watch()
	if now.empty(): return
	if not last_watch.empty() and (now.main_id != last_watch.main_id or now.spins < last_watch.spins or now.rent_paid < last_watch.rent_paid):
		write_row({"kind":"session_end","outcome":"unknown","reason":"new_game_or_load"})
		owner.control_toggles.clear()
		new_session("new_game_or_load")
	last_watch = now
	if now.phase in ["game_over","out_of_money","win","ending"] and not outcome_written:
		write_row({"kind":"outcome","outcome":"won" if now.phase in ["win","ending"] else "lost","native_phase":now.phase})
		outcome_written = true
	if baseline.empty() or before.empty(): return
	if now.title:
		write_row({"kind":"session_end","outcome":"unknown","reason":"returned_to_title"})
		baseline = {}
		return
	var phase = baseline.phase
	# Toggles and consumptions are detectable even if the UI becomes busy.
	if phase in ["spin","removal_token_prompt","rent_due"]:
		for i in range(baseline.items.size()):
			var old = baseline.items[i]
			for item in now.items:
				if item.type == old.type and item.disabled != old.disabled:
					emit_action("toggle:"+str(i),"item_disabled_changed",now)
					return
		if now.spinning and not before.spinning and phase == "spin":
			emit_action("spin","native_spin_started",now)
			return
		if not now.spinning and now.spins == before.spins:
			var counts = count_types(now.items,true)
			for i in range(baseline.items.size()):
				var item = baseline.items[i]
				if counts.get(item.type,0) < item.count:
					var action = "use:" + str(i)
					var supported = false
					for row in advice.get("actions",[]):
						if row.action == action: supported = true
					emit_action(action if supported else null,"manual_item_count_decreased" if supported else "unclassified_item_disappearance",now)
					return
		if now.removals < before.removals:
			var ids = []
			for symbol in now.symbols: ids.append(symbol.native_id)
			var missing = []
			for i in range(baseline.symbols.size()):
				var id = baseline.symbols[i].get("native_id","")
				if not id.empty() and not ids.has(id): missing.append(i)
			emit_action("remove:"+str(missing[0]) if missing.size()==1 else null,"removal_token_and_inventory_delta",now)
			return
	if phase in ["add_tile","add_tile_prompt","add_item","add_item_prompt"]:
		if now.rerolls < before.rerolls:
			emit_action("reroll","reroll_token_spent",now)
			return
		var is_item = phase in ["add_item","add_item_prompt"]
		var old_counts = count_types(before.items if is_item else before.symbols,is_item)
		var new_counts = count_types(now.items if is_item else now.symbols,is_item)
		var matches = []
		for i in range(baseline.cards.size()):
			var kind = baseline.cards[i].type
			if new_counts.get(kind,0) > old_counts.get(kind,0): matches.append(i)
		if not matches.empty():
			emit_action("pick:"+str(matches[0]) if matches.size()==1 else null,"inventory_gain" if matches.size()==1 else "duplicate_candidate_ambiguous",now)
			return
		if now.phase != before.phase and now.phase == "spin" and same_counts(count_types(now.symbols),count_types(before.symbols)) and same_counts(count_types(now.items,true),count_types(before.items,true)):
			emit_action("skip","draft_closed_without_acquisition",now)
			return
	if not before.board_kind.empty() and now.sme.has(before.board_kind) and not before.sme.has(before.board_kind):
		if before.board_kind.begins_with("oil_can"):
			var col = now.respun_essence if before.board_kind == "oil_can_essence" else now.respun
			emit_action("respin:"+str(col) if col >= 0 else "board_skip","native_board_completion_marker",now)
			return
		var changed = []
		if before.board.size() == 20 and now.board.size() == 20:
			for i in range(20):
				if before.board[i] != now.board[i]: changed.append(i)
			if changed.size()==2 and before.board[changed[0]]==now.board[changed[1]] and before.board[changed[1]]==now.board[changed[0]]:
				emit_action("swap:%d:%d" % changed,"two_symbol_states_exchanged",now)
				return
			if changed.empty():
				emit_action(null,"unchanged_board_skip_or_identical_swap_ambiguous",now)
				return
		emit_action(null,"board_transition_ambiguous",now)
		return

func same_counts(a,b):
	if a.size() != b.size(): return false
	for key in a:
		if a[key] != b.get(key,-1): return false
	return true
