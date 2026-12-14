extends "advisor.gd"
var stage = 0
var failures = []
var evidence = []
func start():
	if not test_mode:
		quit(3)
		return
	.start()
	call_deferred("run_test")
func save_result():
	var file = File.new()
	file.open(OS.get_user_data_dir()+"/credit-client-check.json",File.WRITE)
	file.store_string(to_json({"passed":failures.empty() and stage==4,"stage":stage,"failures":failures,"evidence":evidence,"caption":caption.text,"snapshot":snapshot()}))
	file.close()
func run_test():
	yield(create_timer(3),"timeout")
	var pop = main.get_node("Pop-up Sprite/Pop-up")
	var items = main.get_node("Items")
	main.get_node("Title").temp_floor = 20
	pop.floor_selected = true
	main.need_config = false
	main.get_node("Options Sprite/Options").visible = false
	main.new_game()
	pop.reroll_tokens = 10
	for tick in range(400):
		yield(create_timer(0.15),"timeout")
		if pop.emails.size()>0 and pop.emails[0].type=="intro" and pop.locked_in_position:
			pop.resolve_event("<icon_confirm>")
			continue
		if stage==0 and pop.emails.empty():
			items.add_item("credit_card")
			items.just_added_items.clear()
			for item in items.items:
				if item.type=="credit_card": item.saved_value=0
			pop.add_event("add_tile",null)
			stage=1
		var snap = snapshot()
		if stage>0 and not snap.get("busy",true) and not in_flight and last_sent==to_json(snap) and last_response.get("status")=="ready" and snap.phase=="add_tile_prompt":
			var picks=0
			var total=0.0
			var choices=choice_nodes(pop)
			for row in last_response.actions:
				total+=row.probability
				if row.action.begins_with("pick:"):
					picks+=1
					if content.text.find(row.percent + "  " + row.label)<0: failures.append("Missing floating row "+row.action)
			if not body.visible or not badges.empty(): failures.append("Floating list required")
			var expected=30 if stage==3 else 20
			if picks!=expected or choices.size()!=expected: failures.append("Wrong candidate count: "+str(picks))
			if abs(total-1)>0.00001: failures.append("Probability normalization")
			evidence.append({"stage":stage,"picks":picks,"badges":badges.size(),"latency_ms":last_response.latency_ms,"response":last_response,"snapshot":snap.duplicate(true)})
			yield(self,"idle_frame")
			yield(self,"idle_frame")
			var image=get_root().get_texture().get_data()
			image.flip_y()
			image.save_png(OS.get_user_data_dir()+"/credit-stage-"+str(stage)+".png")
			if stage==1:
				pop.resolve_event("reroll_pay")
				stage=2
			elif stage==2:
				pop.resolve_event("skip")
				yield(create_timer(1),"timeout")
				for item in items.items:
					if item.type=="credit_card":
						item.disabled=true
						item.saved_value=1
				items.add_item("credit_card_essence")
				items.just_added_items.clear()
				pop.add_event("add_tile",null)
				stage=3
			else:
				toggle_panel()
				if body.visible: failures.append("F6 hide")
				toggle_panel()
				if not body.visible: failures.append("F6 restore")
				stage=4
				save_result()
				quit(0 if failures.empty() else 2)
				return
		save_result()
	failures.append("Timeout")
	save_result()
	quit(2)
