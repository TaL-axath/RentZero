extends "advisor.gd"
var test_stage = 0
var result_dir = ""
var failures = []
var evidence = []
func start():
	if not test_mode:
		printerr("Requires --advisor-test; never run against a player save")
		quit(3)
		return
	result_dir = OS.get_user_data_dir()
	.start()
	save_json("smoke-marker",{"at":"after-start"})
	call_deferred("run_test")
func save_json(name, value):
	var file = File.new()
	file.open(result_dir + "/" + name + ".json", File.WRITE)
	file.store_string(to_json(value))
	file.close()
func check(condition, message):
	if not condition: failures.append(message)

func capture(name):
	var pop = main.get_node("Pop-up Sprite/Pop-up")
	var total = 0.0
	for row in last_response.get("actions",[]): total += float(row.probability)
	check(abs(total-1.0)<0.0001, name+": probability sum")
	check(last_response.get("status", "") == "ready", name+": ready")
	check(forecast_line.visible and forecast_line.text.find("本期交租") >= 0 and forecast_line.text.find("整局通关") >= 0,name+": state forecast")
	check(last_response.get("estimates",{}).has("win"),name+": value")
	var mapped = []
	for badge in badges:
		check(badge.label.mouse_filter == Control.MOUSE_FILTER_IGNORE, name+": pointer passthrough")
		check(live_node(badge.target), name+": live target")
		if badge.inside:
			var card_index = pop.cards.find(badge.target)
			check(card_index>=0, name+": card mapping")
			for row in last_response.actions:
				if row.action == "pick:"+str(card_index): check(row.percent==badge.label.text,name+": exact probability")
			var rect = Rect2(badge.target.get_global_transform_with_canvas().xform(Vector2.ZERO),badge.target.rect_size*badge.target.get_global_transform_with_canvas().get_scale())
			check(rect.encloses(badge.label.get_global_rect()),name+": badge inside card")
		mapped.append({"text":badge.label.text,"target":str(badge.target.get_path()),"position":str(badge.label.rect_position)})
	if name == "removal": check(body.visible and badges.empty(),name+": separate floating list")
	else: check(body.visible == controls_open and not badges.empty(),name+": inline layout and optional controls window")
	evidence.append({"name":name,"badges":mapped,"update":last_response.get("update")})
	save_json("client-" + name, {"snapshot":snapshot(), "response":last_response})
	var image = get_root().get_texture().get_data()
	image.flip_y()
	image.save_png(result_dir + "/client-" + name + ".png")

func run_test():
	yield(create_timer(3), "timeout")
	var pop = main.get_node("Pop-up Sprite/Pop-up")
	var stats = main.get_node("Stats Sprite/Stats")
	stats.highest_unlocked_floor = 20
	stats.bossfight_unlocked = true
	stats.essences_unlocked = true
	pop.floor_selected = true
	main.get_node("Title").temp_floor = 20
	main.need_config = false
	main.get_node("Options Sprite/Options").first_menu = false
	main.get_node("Options Sprite/Options").visible = false
	save_json("smoke-marker",{"at":"before-new-game"})
	main.new_game()
	save_json("smoke-marker",{"at":"after-new-game"})
	pop.reroll_tokens = 3
	pop.removal_tokens = 3
	for tick in range(100):
		yield(create_timer(0.5), "timeout")
		var snap = snapshot()
		save_json("smoke-status", {"stage":test_stage,"snapshot":snap,"response":last_response})
		if pop.emails.size() and pop.emails[0].type == "intro" and pop.locked_in_position:
			pop.resolve_event("<icon_confirm>")
			continue
		if snap.get("busy",true) or snap.get("title",true):continue
		if in_flight or last_sent != to_json(snap):continue
		var phase = snap.phase
		if test_stage == 0:
			if phase == "intro":pop.resolve_event("<icon_confirm>")
			elif phase == "spin":main.get_node("Reels").spin()
			elif phase == "add_tile" and last_response.get("status") == "ready":
				capture("symbols")
				pop.resolve_event("reroll_pay")
				test_stage = 1
		elif test_stage == 1 and phase == "add_tile" and not in_flight and last_response.get("status") == "ready":
			capture("reroll")
			pop.resolve_event(pop.cards[0].data.type)
			test_stage = 2
		elif test_stage == 2 and phase == "spin":
			pop.add_event("add_item", null)
			test_stage = 3
		elif test_stage == 3 and phase == "add_item" and last_response.get("phase") == "choose_item" and not in_flight:
			capture("items")
			pop.resolve_event(pop.cards[0].data.type)
			test_stage = 4
		elif test_stage == 4 and phase == "spin":
			capture("spin")
			pop.draw_removal_prompt(true)
			test_stage = 5
		elif test_stage == 5 and phase == "removal_token_prompt" and last_response.get("phase") == "spin" and not in_flight:
			capture("removal")
			toggle_panel()
			check(not body.visible and not forecast_line.visible,"F6 hide")
			toggle_panel()
			check(body.visible and forecast_line.visible,"F6 restore")
			var reels = main.get_node("Reels")
			reels.checking_effects = true
			elapsed = 1.0
			poll()
			check(badges.empty() and not body.visible and not forecast_line.visible,"Clear stale suggestions during effects")
			reels.checking_effects = false
			save_json("inline-check", {"passed":failures.empty(),"failures":failures,"evidence":evidence,"test_profile":OS.get_user_data_dir()})
			quit(0 if failures.empty() else 2)
			return
	save_json("inline-check", {"passed":false,"stage":test_stage,"failures":failures})
	quit(2)
