extends "advisor.gd"
var failures = []
var evidence = []
var stage = 0
func start():
	if not test_mode:
		quit(3)
		return
	.start()
	call_deferred("run_test")
func save_result():
	var f = File.new()
	f.open(app_dir.plus_file("controls-check.json"),File.WRITE)
	f.store_string(to_json({"passed":failures.empty() and stage==8,"stage":stage,"failures":failures,"evidence":evidence,"snapshot":snapshot(),"journal":audit.path,"response":last_response,"caption":caption.text,"window_size":[OS.window_size.x,OS.window_size.y],"fullscreen":OS.window_fullscreen}))
	f.close()
func run_test():
	yield(create_timer(3),"timeout")
	var pop = main.get_node("Pop-up Sprite/Pop-up")
	var items = main.get_node("Items")
	var reels = main.get_node("Reels")
	main.get_node("Title").temp_floor = 20
	pop.floor_selected = true
	main.need_config = false
	main.get_node("Options Sprite/Options").visible = false
	main.new_game()
	for tick in range(900):
		yield(create_timer(0.1),"timeout")
		if pop.emails.size()>0 and pop.emails[0].type=="intro" and pop.locked_in_position:
			pop.resolve_event("<icon_confirm>")
			continue
		if stage==0 and pop.emails.empty():
			for kind in ["piggy_bank","oil_can","oil_can_essence","swapping_device","swapping_device_essence"]: items.add_item(kind)
			items.just_added_items.clear()
			for item in items.items:
				if item.type=="oil_can": item.saved_value=item.values[0]-1
			stage=1
		var snap = snapshot()
		if not snap.get("busy",true) and not in_flight and last_sent==to_json(snap) and last_response.get("status")=="ready":
			if stage in [1,2,3] and snap.phase=="spin":
				evidence.append({"stage":stage,"response":last_response,"snapshot":snap})
				if not body.visible: failures.append("Missing controls window")
				if stage==1:
					for item in items.items:
						if item.type=="swapping_device": item.toggle_disabled()
					stage=2
				elif stage==2:
					for item in items.items:
						if item.type=="swapping_device": item.toggle_disabled()
					stage=3
				else:
					for item in items.items:
						if item.type=="piggy_bank": item.destroy()
					stage=4
			elif stage==4 and snap.phase=="spin":
				reels.spin()
				stage=5
			elif stage==5 and not snap.get("board_items",[]).empty():
				var kind = snap.board_items[0]
				evidence.append({"stage":stage,"kind":kind,"response":last_response,"snapshot":snap})
				var expected = 6 if kind.begins_with("oil_can") else 191
				if last_response.actions.size()!=expected: failures.append("Action count "+kind)
				var info = last_response.get("board_advice",{})
				if info.empty() or info.get("deterministic",false) == kind.ends_with("_essence"): failures.append("Wrong controller "+kind)
				if not body.visible: failures.append("Board window hidden")
				var total = 0.0
				for row in last_response.actions:
					total+=row.probability
					if row.action != "board_skip" and row.action != info.get("proposal",""):
						if row.probability != 0: failures.append("Unexpected board probability")
						continue
					if content.text.find(row.percent+"  "+row.label)<0: failures.append("Missing row "+row.action)
				if abs(total-1)>0.00001: failures.append("Probability sum")
				yield(self,"idle_frame")
				var img=get_root().get_texture().get_data()
				img.flip_y()
				img.save_png(app_dir.plus_file("controls-"+kind+".png"))
				if kind=="oil_can":
					pop.resolve_event("<icon_deny>")
				elif kind=="oil_can_essence":
					reels.selected_reels=[reels.reels[1]]
					pop.reels_to_select=0
					pop.resolve_event("<icon_confirm>")
				else:
					var first_icon = reels.displayed_icons[0][0]
					var second_icon = null
					for board_row in reels.displayed_icons:
						for icon in board_row:
							if icon.type != first_icon.type: second_icon = icon
					reels.selected_icons=[first_icon,second_icon]
					pop.symbols_to_select=0
					pop.resolve_event("<icon_confirm>")
					if kind=="swapping_device_essence": stage=6
			elif stage==6 and snap.phase in ["add_tile","add_tile_prompt"]:
				evidence.append({"stage":stage,"response":last_response})
				pop.resolve_event(snap.cards[0].type)
				stage=7
			elif stage==7 and snap.phase=="spin":
				stage=8
				var journal = File.new()
				journal.open(audit.path,File.READ)
				var swaps = 0
				while not journal.eof_reached():
					var line = journal.get_line()
					if line.strip_edges().empty(): continue
					var row = parse_json(line)
					if typeof(row)==TYPE_DICTIONARY and str(row.get("actual_action","")).begins_with("swap:"): swaps += 1
				journal.close()
				if swaps != 2: failures.append("Expected two confirmed swap records, got " + str(swaps))
				save_result()
				quit(0 if failures.empty() else 2)
				return
		save_result()
	failures.append("Timeout")
	save_result()
	quit(2)
