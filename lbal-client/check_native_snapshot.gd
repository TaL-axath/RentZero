extends "advisor.gd"

# Run with --advisor-test against a copied save containing pending symbols.
# Never use this probe against the player's normal save directory.
func start():
	if not test_mode or not "RentZero-Advisor-Test" in OS.get_user_data_dir():
		quit(2)
		return
	.start()
	call_deferred("probe")

func probe():
	yield(create_timer(1.0), "timeout")
	main.continue_game()
	yield(create_timer(2.0), "timeout")
	var pop = main.get_node("Pop-up Sprite/Pop-up")
	var queued = 0
	for reel in main.get_node("Reels").reels:
		queued += reel.icon_types_to_be_added.size()
	if queued == 0:
		print("PROBE_FAIL: fixture needs pending symbols")
		quit(3)
		return
	var normal = false
	for i in range(20):
		yield(create_timer(0.25), "timeout")
		if last_response.get("status") == "ready":
			normal = true
			break
	if not normal:
		print("PROBE_FAIL: no ordinary advice")
		quit(4)
		return
	pop.hex_of_hoarding_trigger = true
	for button in pop.buttons:
		if live_node(button) and button.args == ["skip"]: button.hide()
	last_response = {}
	last_sent = ""
	for i in range(20):
		yield(create_timer(0.25), "timeout")
		if last_response.get("status") == "ready" and pending_json == to_json(snapshot()):
			var total = 0.0
			for action in last_response.actions:
				if action.action == "skip":
					print("PROBE_FAIL: illegal skip")
					quit(5)
					return
				total += action.probability
			if abs(total - 1.0) > 0.00001:
				quit(6)
				return
			print("PROBE_PASS pending_symbols=", queued, " actions=", last_response.actions.size(), " latency_ms=", last_response.latency_ms)
			quit()
			return
	print("PROBE_FAIL: no forced-choice advice")
	quit(7)
