extends SceneTree

var main = null
var request = null
var panel = null
var body = null
var caption = null
var forecast_line = null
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
var overlay_layer = null
var badges = []
var hints_enabled = true
var removal_open = false
var choice_prompt_open = false
var panel_hint = null
var overlay_font = null
var badge_font = null
var service_process = -1
var expected_sha = ""
var controls_open = false
var control_toggles = []
var audit = null
const EXTRA_OPERATION_ITEMS = ["oil_can","oil_can_essence","swapping_device","swapping_device_essence"]


func _init():
	app_dir = get_script().resource_path.get_base_dir()
	var manifest = File.new()
	if manifest.open(app_dir.plus_file("model/manifest.json"), File.READ) == OK:
		var metadata = parse_json(manifest.get_as_text())
		manifest.close()
		if typeof(metadata) == TYPE_DICTIONARY: expected_sha = str(metadata.get("sha256", ""))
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
	# Steam passes --script directly; service startup remains local and asynchronous.
	if not test_mode or "--advisor-test-service" in OS.get_cmdline_args():
		service_process = OS.execute("powershell.exe", ["-NoProfile", "-WindowStyle", "Hidden", "-ExecutionPolicy", "Bypass", "-File", app_dir.plus_file("launch.ps1"), "-CheckOnly", "-GamePid", str(OS.get_process_id())], false)
	if get_root().has_node("Main"):
		main = get_root().get_node("Main")
	else:
		main = load("res://Main.tscn").instance()
		get_root().add_child(main)
		current_scene = main
	make_panel()
	audit = load(app_dir.plus_file("decision_recorder.gd")).new()
	audit.setup(self)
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
	if test_mode:
		OS.window_fullscreen = false
		OS.window_maximized = false
		OS.window_size = Vector2(960,540)

func make_panel():
	var layer = CanvasLayer.new()
	layer.layer = 100
	overlay_layer = layer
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
	overlay_font = font
	badge_font = DynamicFont.new()
	badge_font.font_data = font.font_data
	badge_font.size = 22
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
	fold.text = "F6 提示"
	fold.connect("pressed", self, "toggle_panel")
	header.add_child(fold)
	forecast_line = Label.new()
	forecast_line.add_font_override("font",font)
	forecast_line.add_color_override("font_color",Color(0.65,0.85,1.0))
	forecast_line.mouse_filter = Control.MOUSE_FILTER_IGNORE
	forecast_line.hide()
	column.add_child(forecast_line)
	body = VBoxContainer.new()
	column.add_child(body)
	var hint = Label.new()
	panel_hint = hint
	hint.add_font_override("font", font)
	hint.text = "各符号移除概率 · 未重新归一化 · 可拖动"
	hint.add_color_override("font_color", Color(0.65, 0.72, 0.78))
	body.add_child(hint)
	content = RichTextLabel.new()
	content.rect_min_size = Vector2(360, 240)
	content.add_font_override("normal_font", font)
	content.scroll_active = true
	content.bbcode_enabled = false
	body.add_child(content)
	show_message("等待进入选符号、选物品或旋转界面。")

func toggle_panel():
	hints_enabled = not hints_enabled
	body.visible = hints_enabled and (removal_open or choice_prompt_open or controls_open)
	forecast_line.visible = hints_enabled and not forecast_line.text.empty()
	for badge in badges: badge.label.visible = hints_enabled
	panel.rect_size = Vector2.ZERO


func drag_header(event):
	if event is InputEventMouseButton and event.button_index == BUTTON_LEFT:
		dragging = event.pressed
		if event.pressed: panel_moved = true
		drag_offset = get_root().get_mouse_position() - panel.rect_position

func clear_badges():
	forecast_line.text = ""
	forecast_line.hide()
	for badge in badges:
		if is_instance_valid(badge.label): badge.label.queue_free()
	badges.clear()
	removal_open = false
	choice_prompt_open = false
	controls_open = false
	body.hide()
	panel.rect_size = Vector2.ZERO

func show_message(text):
	clear_badges()
	caption.text = "RentZero · " + text
	content.clear()

func add_badge(target, text, inside, best = false, left = false):
	if not live_node(target) or not target is Control: return
	var label = Label.new()
	label.mouse_filter = Control.MOUSE_FILTER_IGNORE
	label.text = text
	label.add_font_override("font", badge_font)
	label.add_color_override("font_color", Color(0.66,0.98,0.60) if best else Color.white)
	var style = StyleBoxFlat.new()
	style.bg_color = Color(0.025,0.045,0.06,0.94)
	style.content_margin_left = 5
	style.content_margin_right = 5
	style.content_margin_top = 2
	style.content_margin_bottom = 2
	label.add_stylebox_override("normal", style)
	overlay_layer.add_child(label)
	badges.append({"label":label,"target":target,"inside":inside,"left":left})

func position_badges():
	for badge in badges:
		var label = badge.label
		var target = badge.target
		label.visible = hints_enabled and live_node(target) and target.is_visible_in_tree()
		if not label.visible: continue
		var transform = target.get_global_transform_with_canvas()
		var corner = transform.xform(Vector2(target.rect_size.x,0))
		var origin = transform.xform(Vector2.ZERO)
		var extent = label.get_minimum_size()
		label.rect_size = extent
		var pos = corner + Vector2(-extent.x-8,8) if badge.inside else Vector2(corner.x+8,transform.xform(target.rect_size/2).y-extent.y/2)
		if badge.left: pos.x = origin.x-extent.x-8
		if not badge.inside and not badge.left:
			var right = Rect2(Vector2(clamp(pos.x,0,max(0,viewport_size.x-extent.x)),clamp(pos.y,0,max(0,viewport_size.y-extent.y))),extent)
			var left_x = origin.x-extent.x-8
			if left_x >= 0 and panel.get_global_rect().intersects(right) and not panel.get_global_rect().intersects(Rect2(Vector2(left_x,right.position.y),extent)):
				pos.x = left_x
		label.rect_position = Vector2(clamp(pos.x,0,max(0,viewport_size.x-extent.x)),clamp(pos.y,0,max(0,viewport_size.y-extent.y)))

func collect_prompt_icons(node, result, item):
	if not live_node(node): return
	if node is Control and node.get("type") != null and node.get("active") != null and node.has_method("press"):
		var kind = str(node.type)
		if kind == "hover_coin": kind = "coin"
		var database = main.item_database if item else main.tile_database
		if database.has(kind) and (node.type != "coin" or item): result.append(node)
		return
	for child in node.get_children(): collect_prompt_icons(child,result,item)

func choice_nodes(pop):
	if pop.emails.size() == 0: return []
	var phase = pop.emails[0].type
	if phase in ["add_tile", "add_item"]: return pop.cards
	var result = []
	if phase in ["add_tile_prompt", "add_item_prompt"]:
		collect_prompt_icons(pop.label_text,result,phase == "add_item_prompt")
	return result

func choice_type(node):
	if node.get("data") != null: return node.data.type
	return "coin" if node.type == "hover_coin" else node.type

func display_actions(data):
	clear_badges()
	var estimates = data.get("estimates", {})
	if estimates.has("win"):
		var rent = "本期交租 ≈ %.1f%%   ·   " % (100.0*float(estimates.rent)) if estimates.has("rent") else ""
		var ref_label = "旧策略参考 · " if estimates.has("reference") else ""
		forecast_line.text = ref_label + rent + "整局通关 ≈ %.1f%%" % (100.0*float(estimates.win))
		forecast_line.visible = hints_enabled
	var pop = main.get_node("Pop-up Sprite/Pop-up")
	var menu = main.get_node("Menus").buttons_menu
	var choices = choice_nodes(pop)
	removal_open = pop.emails.size()>0 and pop.emails[0].type == "removal_token_prompt"
	choice_prompt_open = pop.emails.size()>0 and pop.emails[0].type in ["add_tile_prompt","add_item_prompt"]
	controls_open = data.phase == "board_modify" or data.phase == "rent_due"
	for row in data.actions:
		if str(row.action).begins_with("toggle:") or str(row.action).begins_with("use:"): controls_open = true
	body.visible = hints_enabled and (removal_open or choice_prompt_open or controls_open)
	panel_hint.text = "候选按概率排序 · 可滚动 · 可拖动" if choice_prompt_open else "各符号移除概率 · 未重新归一化 · 可拖动"
	if controls_open: panel_hint.text = "行列从左上角计数 · 概率未重新归一化 · 可拖动"
	var board_info = data.get("board_advice", {})
	if not board_info.empty():
		var mode = "固定策略" if board_info.deterministic else "精华使用概率"
		panel_hint.text = "%s · 操作预估增收 %.1f 金 · 左上角起算" % [mode, float(board_info.estimated_gain)]
	content.clear()
	for index in data.get("unsupported_cards",[]):
		if int(index) < choices.size(): add_badge(choices[int(index)],"模型不支持",true)
	var spin_probability = 0.0
	var removal_probability = 0.0
	var recommend_removal = str(data.actions[0].action).begins_with("remove:")
	var first = true
	for row in data.actions:
		var action = str(row.action)
		if not board_info.empty() and action != "board_skip" and action != board_info.proposal: continue
		if controls_open:
			if not action.begins_with("remove:"):
				content.push_color(Color(0.66,0.94,0.57) if first else Color(0.88,0.91,0.95))
				content.add_text(row.percent + "  " + row.label + "\n\n")
				content.pop()
		if choice_prompt_open:
			content.push_color(Color(0.66,0.94,0.57) if first else Color(0.88,0.91,0.95))
			content.add_text(row.percent + "  " + row.label + "\n\n")
			content.pop()
			first = false
			continue
		if action.begins_with("pick:"):
			var index = int(action.split(":")[1])
			if index < choices.size(): add_badge(choices[index],row.percent,true,first)
		elif action == "spin":
			spin_probability = float(row.probability)
			if not removal_open: add_badge(menu.spin_button,row.percent,false,first)
		elif action in ["skip","reroll"]:
			var argument = "skip" if action == "skip" else "reroll_pay"
			for button in pop.buttons:
				if live_node(button) and button.active and button.call == "resolve_event" and button.args == [argument]:
					add_badge(button,row.percent,false,first)
		elif action.begins_with("remove:"):
			removal_probability += float(row.probability)
			if removal_open:
				content.push_color(Color(0.66,0.94,0.57) if first else Color(0.88,0.91,0.95))
				content.add_text(row.percent + "  " + row.label + "\n\n")
				content.pop()
		first = false
	if data.phase == "spin" and not removal_open:
		add_badge(menu.removal_button,"%.1f%%" % (100.0*removal_probability),false,recommend_removal,true)
	if removal_open:
		content.add_text("不移除（旋转）：%.1f%%" % (100.0*spin_probability))
	caption.text = "RentZero · %s · %s" % [data.get("edition","u%d" % int(data.update)),"棋盘 / 物品操作" if controls_open else "多候选选择建议" if choice_prompt_open else "移除建议" if removal_open else "策略概率 / F6"]
	panel.rect_size = Vector2.ZERO
	position_badges()


func poll():
	var delta = 0.05
	var active_main = get_root().get_node_or_null("Main")
	if not live_node(main) or main != active_main:
		main = active_main
		clear_badges()
		current_json = ""
		last_sent = ""
		pending_json = ""
		if in_flight and is_instance_valid(request): request.cancel_request()
		in_flight = false
	if not live_node(main) or request == null: return false
	if test_mode:
		var test_options = main.get_node("Options Sprite/Options")
		test_options.fullscreen = false
		test_options.resolution_x = 960
		test_options.resolution_y = 540
		OS.window_fullscreen = false
		OS.window_maximized = false
		if OS.window_size != Vector2(960,540): OS.window_size = Vector2(960,540)
	var size = get_root().get_visible_rect().size
	if size != viewport_size:
		viewport_size = size
		badge_font.size = int(clamp(size.y/576.0*16.0,16,30))
		if not panel_moved: panel.rect_position = Vector2(max(0,size.x-panel.rect_size.x-12),12)
	# The initial waiting message can be wider than the live panel.
	if not panel_moved and not body.visible:
		panel.rect_position = Vector2(max(0,size.x-panel.rect_size.x-12),12)
	var f6 = Input.is_key_pressed(KEY_F6)
	if f6 and not f6_held: toggle_panel()
	f6_held = f6
	if not Input.is_mouse_button_pressed(BUTTON_LEFT): dragging = false
	if dragging:
		var drag_position = get_root().get_mouse_position() - drag_offset
		panel.rect_position = Vector2(clamp(drag_position.x,0,max(0,get_root().size.x-panel.rect_size.x)),clamp(drag_position.y,0,max(0,get_root().size.y-32)))
	position_badges()
	if audit != null:
		audit.tick()
		if audit.write_error and caption.text.find("记录失败") < 0: caption.text += " · 记录失败"
	elapsed += delta
	if elapsed < 0.25: return false
	elapsed = 0
	var snap = snapshot()
	if snap.get("title", true) or snap.get("busy", true):
		current_json = ""
		last_sent = ""
		show_message("等待进入对局…" if snap.get("title", false) else "等待当前动画或界面完成…")
		return false
	if audit != null: audit.observe(snap)
	current_json = to_json(snap)
	if current_json != pending_json: show_message("状态已变化，等待重新计算…")
	if in_flight or current_json == last_sent: return false
	pending_json = current_json
	last_sent = current_json
	in_flight = true
	show_message("正在计算…")
	var error = request.request("http://127.0.0.1:" + str(port) + "/advise", ["Content-Type: application/json"], true, HTTPClient.METHOD_POST, pending_json)
	if error != OK:
		in_flight = false
		last_sent = ""
		show_message("服务启动中 / 未连接，正在重试…")
	return false

func response(result, code, _headers, bytes):
	in_flight = false
	if not live_node(main) or main != get_root().get_node_or_null("Main"):
		last_sent = ""
		return
	if pending_json != current_json or pending_json != to_json(snapshot()):
		clear_badges()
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
	if (expected_sha.empty() and not test_mode) or (not expected_sha.empty() and (data.get("sha256", "") != expected_sha or data.get("policy", "") != "fixed")):
		last_sent = ""
		show_message("模型版本不匹配，请检查本地服务。")
		return
	last_response = data
	caption.text = "RentZero · 固定 " + str(data.get("edition","u" + str(int(data.get("update", 0)))))
	if data.get("status") != "ready":
		show_message(data.get("error", "当前界面无需模型建议。"))
		return
	display_actions(data)
	if audit != null: audit.arm(parse_json(pending_json), data)

func fields(node, keys):
	var result = {}
	for key in keys: result[key] = node.get(key)
	return result

func symbol_record(icon):
	var row = fields(icon, ["type", "times_displayed", "times_coins_given", "permanent_bonus", "permanent_multiplier", "saved_value"])
	row["native_id"] = str(icon.get_instance_id())
	return row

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
	var choices = choice_nodes(pop)
	var board_kind = current_board_kind(pop)
	var board_prompt = not board_kind.empty()
	var icon_prompt = phase in ["add_tile_prompt", "add_item_prompt"]
	var settled_popup = pop.locked_in_position or ((icon_prompt or board_prompt) and not pop.closed and pop.delay_timer <= 0 and pop.prompt_delay <= 0 and (board_prompt or choices.size()>0))
	var draft_ready = phase in ["add_tile", "add_item", "add_tile_prompt", "add_item_prompt"] and settled_popup and pop.offset_y == pop.offset_top and choices.size() > 0
	for card in choices:
		if not live_node(card) or not card.active: draft_ready = false
	var busy = reels.spinning or reels.effects_playing or reels.counting_symbols or (reels.checking_effects and not board_prompt) or landlord.anim_time > 0
	busy = busy or (coins.queued_increase != 0 and not draft_ready) or coin_sum.value != 0 or hp_sum.adding
	var settled_coins = coins.coins + coins.queued_increase if draft_ready else coins.coins
	if pop.emails.size() > 0 and (pop.offset_y != pop.offset_top or not settled_popup): busy = true
	if title or busy: return {"title":title, "busy":busy,"phase":pop.emails[0].type if pop.emails.size() else "spin","spinning":reels.spinning,"effects":reels.effects_playing,"counting":reels.counting_symbols,"checking":reels.checking_effects,"offset":pop.offset_y,"top":pop.offset_top,"locked":pop.locked_in_position}
	if not phase in ["spin", "add_tile", "add_item", "add_tile_prompt", "add_item_prompt", "removal_token_prompt", "rent_due", "oil_can_prompt", "oil_can_essence_prompt", "swap_prompt_1", "swapping_device_essence_prompt"]: return waiting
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
	var board = []
	var board_items = []
	var board_multipliers = []
	if board_prompt:
		for y in range(4):
			for x in range(5):
				if reels.displayed_icons.size() <= y or reels.displayed_icons[y].size() <= x: return waiting
				var icon = reels.displayed_icons[y][x]
				if not live_node(icon): return waiting
				var index = null
				for i in range(symbols.size()):
					if symbols[i].get("native_id", "") == str(icon.get_instance_id()): index = i
				board.append({"position":y*5+x,"inventory_index":index,"symbol":symbol_record(icon)})
		board_items.append(board_kind)
		for kind in EXTRA_OPERATION_ITEMS:
			if EXTRA_OPERATION_ITEMS.find(kind) <= EXTRA_OPERATION_ITEMS.find(board_kind): continue
			for item in items:
				if item.type == kind and not item.disabled and not pop.sme_this_spin.has(kind): board_items.append(kind)
		for item in items:
			if item.type == "oil_can" and item.saved_value < 0: item.saved_value += main.item_database.oil_can.values[0]
		if pop.respun_essence_reel >= 0:
			var positions = []
			for y in range(4): positions.append(y*5+int(pop.respun_essence_reel))
			board_multipliers.append(["oil_can_essence",positions,main.item_database.oil_can_essence.values[1]])
		for item in inventory.items:
			if item.type == "swapping_device_essence" and item.symbol_trigger:
				var positions = []
				for icon in item.affected_symbols:
					if live_node(icon): positions.append(int(icon.grid_position.y)*5+int(icon.grid_position.x))
				board_multipliers.append(["swapping_device_essence",positions,item.values[2]])
	var cards = []
	if phase in ["add_tile", "add_item", "add_tile_prompt", "add_item_prompt"]:
		for card in choices:
			if live_node(card):
				cards.append({"type":choice_type(card),"active":card.active})
				names[choice_type(card)] = tr(choice_type(card))
			else: return waiting
	if phase in ["add_tile_prompt", "add_item_prompt"]:
		var expected = pop.symbols_to_choose_from if phase == "add_tile_prompt" else pop.items_to_choose_from
		if choices.size() != expected: return waiting
	var buttons = []
	for button in pop.buttons:
		if live_node(button) and button.active and button.is_visible_in_tree() and button.call == "resolve_event" and button.args.size() == 1:
			buttons.append(button.args[0])
	var p = fields(pop,["current_floor","current_modded_floor","spins","times_rent_paid","rent_values","reroll_tokens","removal_tokens","essence_tokens","permanent_bonuses","destroyed_symbol_types","removed_symbol_types","forced_rarities","rarity_bonuses","symbols_to_choose_from","comfy_pillow_triggers","comfy_pillow_essence_triggers","reroll_cost","removal_cost","just_rerolled","hex_of_hoarding_trigger","endless_mode"])
	return {"title":false,"busy":false,"phase":phase,"control_toggles":control_toggles.duplicate(),"board":board,"board_items":board_items,"board_multipliers":board_multipliers,"popup":p,"cards":cards,"buttons":buttons,"symbols":symbols,"items":items,"names":names,
		"emails":pop.emails,"constraint":pop.emails[0].extra_values if pop.emails.size() else {},"coins":settled_coins,
		"unlocked":stats.essences_unlocked,"bossfight":stats.bossfight_unlocked,
		"boss":{"active":pop.doing_boss_fight,"hp":landlord.hp,"max_hp":landlord.max_hp,"fine_print":landlord.fine_print,"queued":landlord.queued_fine_print},
		"boss_counter":landlord.fine_print_counter,"boss_available":landlord.possible_fine_print,"stolen_symbols":landlord.stolen_symbols,"stolen_items":landlord.stolen_items,
		"destroyed_items":inventory.destroyed_items,"destroyed_item_types":inventory.destroyed_item_types,"total_peppers":inventory.total_peppers,
		"recently_destroyed_items":inventory.recently_destroyed_items,"just_added_items":inventory.just_added_items,
		"credit_end_items":inventory.item_types_at_end_of_spin,"credit_essence_bonus":inventory.has_just_destroyed_unmodded_item("credit_card_essence"),
		"taken":main.group_database.symbols.taken,"passed":main.group_database.symbols.passed}


func current_board_kind(pop):
	if pop.emails.empty(): return ""
	var email = pop.emails[0]
	if email.type in ["oil_can_prompt", "oil_can_essence_prompt"]:
		return "oil_can_essence" if str(email.get("text", "")).find("<icon_oil_can_essence>") >= 0 else "oil_can"
	if email.type in ["swap_prompt_1", "swapping_device_essence_prompt"]:
		return "swapping_device_essence" if str(email.get("text", "")).find("<icon_swapping_device_essence>") >= 0 else "swapping_device"
	return ""
