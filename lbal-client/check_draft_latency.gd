extends "advisor.gd"
var samples = []
var result_path = ""
var offer_key = ""
var offer_started = 0
func start():
	if not test_mode:
		quit(2)
		return
	result_path = OS.get_user_data_dir()+"/advisor-latency-check.json"
	.start()
	call_deferred("probe")
func save_result():
	var file = File.new()
	file.open(result_path,File.WRITE)
	file.store_string(to_json(samples));file.close()
func probe():
	yield(create_timer(2),"timeout")
	var pop = main.get_node("Pop-up Sprite/Pop-up")
	main.get_node("Title").temp_floor = 20
	pop.floor_selected = true
	main.need_config = false
	main.get_node("Options Sprite/Options").visible = false
	main.new_game()
	main.get_node("Coins").coins = 10000
	pop.reroll_tokens = 3
	for tick in range(900):
		yield(create_timer(0.1),"timeout")
		var phase = pop.emails[0].type if pop.emails.size() else "spin"
		var snap = snapshot()
		var ready = not snap.get("busy",true) and not snap.get("title",true)
		var stable = ready and not in_flight and pending_json == to_json(snap) and last_sent == pending_json and last_response.get("status") == "ready"
		var key = str(pop.spins)+":"+str(pop.times_rent_paid)+":"+phase
		if phase in ["add_tile","add_item"]:
			if key != offer_key:
				offer_key = key;offer_started = OS.get_ticks_msec();last_response = {}
			if stable:
				samples.append({"phase":phase,"rent_paid":pop.times_rent_paid,"spins":pop.spins,"wait_ms":OS.get_ticks_msec()-offer_started,"inference_ms":last_response.get("latency_ms"),"snapshot":snap})
				save_result()
				if pop.times_rent_paid >= 1:
					if not verify(snap.coins == 9000, "latency/state invariant"): return
					if not verify(main.get_node("Coins").queued_increase < 0, "latency/state invariant"): return
					if not verify(OS.get_ticks_msec()-offer_started < 2000, "latency/state invariant"): return
					var stable_json = to_json(snap)
					yield(create_timer(0.5),"timeout")
					if not verify(snapshot().coins == 9000, "latency/state invariant"): return
					if not verify(to_json(snapshot()) == stable_json, "latency/state invariant"): return
					var reels = main.get_node("Reels")
					reels.checking_effects = true
					if not verify(snapshot().busy, "latency/state invariant"): return
					reels.checking_effects = false
					var previous_size = snapshot().symbols.size()
					pop.permanent_bonuses.append({"type":"ore","bonus":2})
					reels.reels[0].icon_types_to_be_added.append("ore")
					var queued_snapshot = snapshot()
					if not verify(not queued_snapshot.busy, "latency/state invariant"): return
					if not verify(queued_snapshot.symbols.size() == previous_size+1, "latency/state invariant"): return
					var found = false
					for symbol in queued_snapshot.symbols:
						if symbol.type == "ore" and symbol.permanent_bonus == 2: found = true
					if not verify(found, "latency/state invariant"): return
					samples.append({"passed":true,"coin_balance":9000,"snapshot_stable_during_counting":true,"effects_still_block":true,"pending_symbol_bonus":true})
					save_result()
					quit()
					return
				pop.resolve_event(pop.cards[0].data.type)
			elif OS.get_ticks_msec()-offer_started > 10000:
				samples.append({"timeout":true,"phase":phase,"snapshot":snap,"last_response":last_response,"pending_match":pending_json==to_json(snap),"in_flight":in_flight});save_result();quit(3);return
		elif phase == "spin" and ready:
			pop.rent_values = [1000,0]
			pop.add_event("rent_due",null)
		elif pop.locked_in_position and pop.offset_y == pop.offset_top:
			for button in pop.buttons:
				if live_node(button) and button.active and button.is_visible_in_tree() and button.call == "resolve_event":
					pop.resolve_event(button.args[0]);break
	samples.append({"timeout":true,"phase":pop.emails[0].type if pop.emails.size() else "spin"});save_result();quit(4)

func verify(condition, label):
	if not condition:
		print("PROBE_FAIL: ",label)
		quit(5)
		return false
	return true
