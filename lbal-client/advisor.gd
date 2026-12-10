extends SceneTree

var main = null
var request = null
var panel = null
var body = null
var caption = null
var content = null
var elapsed = 0.0
var in_flight = false
var current_json = ""
var pending_json = ""
var last_sent = ""
var dragging = false
var drag_offset = Vector2.ZERO
var last_response = {}
var port = 8876
var test_mode = false
var app_dir = ""
var f6_held = false
var panel_moved = false
var viewport_size = Vector2.ZERO

func _init():
	app_dir = get_script().resource_path.get_base_dir()
	for arg in OS.get_cmdline_args():
		if arg.begins_with("--advisor-port="): port = int(arg.split("=")[1])
		if arg == "--advisor-test": test_mode = true
	if test_mode:
		ProjectSettings.set_setting("application/config/use_custom_user_dir", true)
		ProjectSettings.set_setting("application/config/custom_user_dir_name", "RentZero-Advisor-Test")
		var test_directory = Directory.new()
		test_directory.make_dir_recursive(OS.get_user_data_dir())
	call_deferred("start")

func start():
	if get_root().has_node("Main"):
		main = get_root().get_node("Main")
	else:
		main = load("res://Main.tscn").instance()
		get_root().add_child(main)
		current_scene = main
	make_panel()
	request = HTTPRequest.new()
	request.timeout = 4.0
	get_root().add_child(request)
	request.connect("request_completed", self, "response")
	var timer = Timer.new()
	timer.wait_time = 0.05
	timer.connect("timeout", self, "poll")
	get_root().add_child(timer)
	timer.start()
	OS.set_window_title("Luck be a Landlord · RentZero")

func make_panel():
	var layer = CanvasLayer.new()
	layer.layer = 100
	get_root().add_child(layer)
	panel = PanelContainer.new()
	layer.add_child(panel)
	panel.rect_position = Vector2(max(0, get_root().get_visible_rect().size.x - 350), 12)
	panel.rect_min_size = Vector2(380, 0)
	var style = StyleBoxFlat.new()
	style.bg_color = Color(0.035, 0.065, 0.10, 0.94)
	style.border_color = Color(0.36, 0.65, 0.52)
	style.set_border_width_all(1)
	style.content_margin_left = 10
	style.content_margin_right = 10
	style.content_margin_top = 8
	style.content_margin_bottom = 8
	panel.add_stylebox_override("panel", style)
	var font = DynamicFont.new()
	font.font_data = load("res://NotoSansSC-Regular.otf")
	font.size = 17
	panel.add_font_override("font", font)
	var column = VBoxContainer.new()
	panel.add_child(column)
	var header = HBoxContainer.new()
	column.add_child(header)
	caption = Label.new()
	caption.add_font_override("font", font)
	caption.text = "RentZero · 固定权重"
	caption.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	caption.mouse_filter = Control.MOUSE_FILTER_STOP
	caption.connect("gui_input", self, "drag_header")
	header.add_child(caption)
	var fold = Button.new()
	fold.add_font_override("font", font)
	fold.text = "F6 收起"
	fold.connect("pressed", self, "toggle_panel")
	header.add_child(fold)
	body = VBoxContainer.new()
	column.add_child(body)
	var hint = Label.new()
	hint.add_font_override("font", font)
	hint.text = "模型策略概率 · 拖动标题可移动"
	hint.add_color_override("font_color", Color(0.65, 0.72, 0.78))
	body.add_child(hint)
	content = RichTextLabel.new()
	content.rect_min_size = Vector2(360, 280)
	content.add_font_override("normal_font", font)
	content.scroll_active = true
	content.bbcode_enabled = false
	body.add_child(content)
	show_message("等待进入选符号、选物品或旋转界面。")

func toggle_panel():
	body.visible = not body.visible
	panel.rect_size = Vector2.ZERO

func drag_header(event):
	if event is InputEventMouseButton and event.button_index == BUTTON_LEFT:
		dragging = event.pressed
		if event.pressed: panel_moved = true
		drag_offset = get_root().get_mouse_position() - panel.rect_position

func show_message(text):
	content.clear()
	content.add_text(text)

func poll():
	var delta = 0.05
	var active_main = get_root().get_node_or_null("Main")
	if not live_node(main) or main != active_main:
		main = active_main
		current_json = ""
		last_sent = ""
		pending_json = ""
		if in_flight and is_instance_valid(request): request.cancel_request()
		in_flight = false
	if not live_node(main) or request == null: return false
	var size = get_root().get_visible_rect().size
	if size != viewport_size:
		viewport_size = size
		if not panel_moved: panel.rect_position = Vector2(max(0,size.x-panel.rect_size.x-12),12)
	var f6 = Input.is_key_pressed(KEY_F6)
	if f6 and not f6_held: toggle_panel()
	f6_held = f6
	if not Input.is_mouse_button_pressed(BUTTON_LEFT): dragging = false
	if dragging:
		var drag_position = get_root().get_mouse_position() - drag_offset
		panel.rect_position = Vector2(clamp(drag_position.x,0,max(0,get_root().size.x-panel.rect_size.x)),clamp(drag_position.y,0,max(0,get_root().size.y-32)))
	elapsed += delta
	if elapsed < 0.25: return false
	elapsed = 0
	var snap = snapshot()
	if snap.get("title", true) or snap.get("busy", true):
		current_json = ""
		last_sent = ""
		show_message("等待当前动画或界面完成…")
		return false
	current_json = to_json(snap)
	if current_json != pending_json and in_flight: show_message("状态已变化，等待重新计算…")
	if in_flight or current_json == last_sent: return false
	pending_json = current_json
	last_sent = current_json
	in_flight = true
	show_message("正在计算…")
	var error = request.request("http://127.0.0.1:" + str(port) + "/advise", ["Content-Type: application/json"], true, HTTPClient.METHOD_POST, pending_json)
	if error != OK:
		in_flight = false
		last_sent = ""
		show_message("推理服务未连接，请通过启动脚本打开游戏。")
	return false

func response(result, code, _headers, bytes):
	in_flight = false
	if not live_node(main) or main != get_root().get_node_or_null("Main"):
		last_sent = ""
		return
	if pending_json != current_json or pending_json != to_json(snapshot()):
		last_sent = ""
		return
	if result != HTTPRequest.RESULT_SUCCESS or code != 200:
		last_sent = ""
		show_message("推理服务连接失败，正在重试…")
		return
	var data = parse_json(bytes.get_string_from_utf8())
	if typeof(data) != TYPE_DICTIONARY:
		last_sent = ""
		return
	last_response = data
	caption.text = "RentZero · 固定 u" + str(int(data.get("update", 0)))
	if data.get("status") != "ready":
		show_message(data.get("error", "当前界面无需模型建议。"))
		return
	content.clear()
	var first = true
	for row in data.actions:
		content.push_color(Color(0.66, 0.94, 0.57) if first else Color(0.88, 0.91, 0.95))
		content.add_text(row.percent + "  " + row.label + "\n\n")
		content.pop()
		first = false

func fields(node, keys):
	var result = {}
	for key in keys: result[key] = node.get(key)
	return result

func symbol_record(icon):
	return fields(icon, ["type", "times_displayed", "times_coins_given", "permanent_bonus", "permanent_multiplier", "saved_value"])

func live_node(node):
	return is_instance_valid(node) and node.is_inside_tree() and not node.is_queued_for_deletion()

func snapshot():
	var waiting = {"title":false, "busy":true}
	if not live_node(main) or main != get_root().get_node_or_null("Main"): return waiting
	var pop = main.get_node_or_null("Pop-up Sprite/Pop-up")
	var reels = main.get_node_or_null("Reels")
	var inventory = main.get_node_or_null("Items")
	var landlord = main.get_node_or_null("Landlord")
	var coins = main.get_node_or_null("Coins")
	var title_node = main.get_node_or_null("Title")
	var options = main.get_node_or_null("Options Sprite/Options")
	var coin_sum = main.get_node_or_null("Sums/Coin Sum")
	var hp_sum = main.get_node_or_null("Sums/HP Sum")
	var stats = main.get_node_or_null("Stats Sprite/Stats")
	for node in [pop,reels,inventory,landlord,coins,title_node,options,coin_sum,hp_sum,stats]:
		if not live_node(node): return waiting
	var title = title_node.visible or options.visible
	var phase = pop.emails[0].type if pop.emails.size() else "spin"
	# Coins.update moves an already settled delta into the displayed balance.
	# At an actionable draft, do not wait one animation tick per coin paid.
	# Preserve all gameplay/effect and unsettled Coin Sum guards below.
	var draft_ready = phase in ["add_tile", "add_item"] and pop.locked_in_position and pop.offset_y == pop.offset_top and pop.cards.size() > 0
	for card in pop.cards:
		if not live_node(card) or not card.active: draft_ready = false
	var busy = reels.spinning or reels.effects_playing or reels.counting_symbols or reels.checking_effects or landlord.anim_time > 0
	busy = busy or (coins.queued_increase != 0 and not draft_ready) or coin_sum.value != 0 or hp_sum.adding
	var settled_coins = coins.coins + coins.queued_increase if draft_ready else coins.coins
	if pop.emails.size() > 0 and (pop.offset_y != pop.offset_top or not pop.locked_in_position): busy = true
	if title or busy: return {"title":title, "busy":busy,"phase":pop.emails[0].type if pop.emails.size() else "spin","spinning":reels.spinning,"effects":reels.effects_playing,"counting":reels.counting_symbols,"checking":reels.checking_effects,"offset":pop.offset_y,"top":pop.offset_top,"locked":pop.locked_in_position}
	if not phase in ["spin", "add_tile", "add_item", "removal_token_prompt"]: return waiting
	var symbols = []
	var names = {}
	for reel in reels.reels:
		if not live_node(reel): return waiting
		for icon in reel.icons:
			if not live_node(icon): return waiting
			if icon.type != "empty" and not icon.destroyed and not icon.removed:
				symbols.append(symbol_record(icon))
				names[icon.type] = tr(icon.type)
		# The native pending queue contains symbol ID strings, not dictionaries.
		for queued in reel.icon_types_to_be_added:
			if typeof(queued) != TYPE_STRING: return waiting
			var row = {"type":queued, "times_displayed":0, "times_coins_given":0, "permanent_bonus":0, "permanent_multiplier":1, "saved_value":0}
			for bonus in pop.permanent_bonuses:
				var applies = bonus.get("type", "") == queued
				if not bonus.has("type") and bonus.has("groups"):
					applies = main.group_database.symbols.get(bonus.groups, []).has(queued)
				if applies:
					if bonus.has("bonus"): row.permanent_bonus += bonus.bonus
					elif bonus.has("multiplier"): row.permanent_multiplier *= bonus.multiplier
			symbols.append(row)
			names[queued] = tr(queued)
	var items = []
	for item in inventory.items:
		if not live_node(item): return waiting
		if not item.destroyed:
			items.append({"type":item.type,"count":item.item_count,"saved_value":item.saved_value,"disabled":item.disabled,"destroy_counters":item.destroy_counters})
			names[item.type] = tr(item.type)
	var cards = []
	if phase in ["add_tile", "add_item"]:
		for card in pop.cards:
			if live_node(card):
				cards.append({"type":card.data.type,"active":card.active})
				names[card.data.type] = tr(card.data.type)
			else: return waiting
	var buttons = []
	for button in pop.buttons:
		if live_node(button) and button.active and button.is_visible_in_tree() and button.call == "resolve_event" and button.args.size() == 1:
			buttons.append(button.args[0])
	var p = fields(pop,["current_floor","current_modded_floor","spins","times_rent_paid","rent_values","reroll_tokens","removal_tokens","essence_tokens","permanent_bonuses","destroyed_symbol_types","removed_symbol_types","forced_rarities","rarity_bonuses","symbols_to_choose_from","comfy_pillow_triggers","comfy_pillow_essence_triggers","reroll_cost","removal_cost","just_rerolled","hex_of_hoarding_trigger","endless_mode"])
	return {"title":false,"busy":false,"phase":phase,"popup":p,"cards":cards,"buttons":buttons,"symbols":symbols,"items":items,"names":names,
		"emails":pop.emails,"constraint":pop.emails[0].extra_values if pop.emails.size() else {},"coins":settled_coins,
		"unlocked":stats.essences_unlocked,"bossfight":stats.bossfight_unlocked,
		"boss":{"active":pop.doing_boss_fight,"hp":landlord.hp,"max_hp":landlord.max_hp,"fine_print":landlord.fine_print,"queued":landlord.queued_fine_print},
		"boss_counter":landlord.fine_print_counter,"boss_available":landlord.possible_fine_print,"stolen_symbols":landlord.stolen_symbols,"stolen_items":landlord.stolen_items,
		"destroyed_items":inventory.destroyed_items,"destroyed_item_types":inventory.destroyed_item_types,"total_peppers":inventory.total_peppers,
		"recently_destroyed_items":inventory.recently_destroyed_items,"just_added_items":inventory.just_added_items,
		"taken":main.group_database.symbols.taken,"passed":main.group_database.symbols.passed}
