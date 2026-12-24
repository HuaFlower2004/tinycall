# Everything the trained models get wrong

The answers of the first run (seed 0) of the models that were trained on all sentences.
Written by `python benchmarks/tables.py`.

## home, real people: 41 of 158

| request | answer | right would be | mistake |
| --- | --- | --- | --- |
| turn down the lights to medium | `set_light(room=..., on=False, brightness=50)` | `set_light(room=..., on=True, brightness=50)` | wrong value: true or false |
| turn off overhead light | `set_light(room='hall', on=False)` | `set_light(room=..., on=False)` | made up something that was not said |
| no lights in the kitchen | `set_light(room='kitchen', on=...)` | `set_light(room='kitchen', on=False)` | asked for something that was said |
| please turn on my balcony lights | `set_light(room='bathroom', on=True)` | `no_call` | called a function although none fits |
| lower the intensity of light | `set_light(room=..., on=False)` | `set_light(room=..., on=True)` | wrong value: true or false |
| i want dimmer lights | `set_light(room=..., on=False)` | `set_light(room=..., on=True)` | wrong value: true or false |
| adjust the lights to a lower setting please | `set_light(room=..., on=False)` | `set_light(room=..., on=True)` | wrong value: true or false |
| hi can you please turn lower the lights | `set_light(room=..., on=False)` | `set_light(room=..., on=True)` | wrong value: true or false |
| color of light should be dimmed bright | `set_light(room=..., on=False, brightness=50)` | `set_light(room=..., on=True)` | wrong value: true or false |
| lower the overhead lights | `set_light(room='hall', on=False)` | `set_light(room=..., on=True)` | made up something that was not said |
| can you increase the brightness in the room | `set_light(room='bedroom', on=True, brightness=100)` | `set_light(room=..., on=True)` | made up something that was not said |
| please turn up the screen brightness all the way | `set_light(room='everywhere', on=True, brightness=100)` | `no_call` | called a function although none fits |
| make the house lights amber at six p. m. | `set_alarm(at='18:00')` | `no_call` | called a function although none fits |
| change the lights in the living room to green and red | `set_light(room='living_room', on=True); set_light(room='living_room', on=False)` | `no_call` | called a function although none fits |
| play let me love you by ariana grande | `play(music='let me love you', volume=100); play(music='ariana grande')` | `play(music='let me love you by ariana grande')` | wrong number of calls |
| play my favorite song from last year | `play(music=...)` | `play(music='my favorite song from last year')` | asked for something that was said |
| play my spotify dance play list | `play(music='spotify dance'); play(music='spotify')` | `play(music='dance')` | wrong number of calls |
| play music from my rock list | `play(music=...)` | `play(music='rock')` | asked for something that was said |
| turn the vibrate off from speaker | `stop_music()` | `no_call` | called a function although none fits |
| please mute for five minutes | `stop_music(); start_timer(minutes=5)` | `no_call` | called a function although none fits |
| set the speakers to mute | `play(music=..., volume=0)` | `stop_music()` | wrong function |
| i want to set an alarm when i'm driving home tomorrow to remember to stop at the store and get food | `stop_music()` | `set_alarm(at=...)` | wrong function |
| wake me up in thirty minutes | `set_alarm(at='03:00')` | `start_timer(minutes=30)` | wrong function |
| please update my grocery list with one gallon of two percent milk | `add_to_shopping_list(items=['one gallon', 'two percent milk'])` | `add_to_shopping_list(items=['one gallon of two percent milk'])` | wrong value: list |
| create a playlist | `play(music=...)` | `no_call` | called a function although none fits |
| add the post office to my list of errands for saturday | `add_to_shopping_list(items=['post office', 'saturday'])` | `no_call` | called a function although none fits |
| open meeting time | `set_alarm(at=...)` | `no_call` | called a function although none fits |
| remind me i take mom to the hairdresser's thursday at one thousand one hundred am | `set_alarm(at='11:10', days=['thursday'])` | `no_call` | called a function although none fits |
| 请关掉我儿子房间的灯 | `set_light(room='bedroom', on=False)` | `no_call` | called a function although none fits |
| 把台灯关了 | `set_light(room='living_room', on=False)` | `set_light(room=..., on=False)` | made up something that was not said |
| 晚上九点三十分关掉卧室的灯 | `set_light(room='bedroom', on=False, brightness=30)` | `no_call` | called a function although none fits |
| 请把屋子里的灯关掉 | `set_light(room='living_room', on=False)` | `set_light(room='everywhere', on=False)` | wrong value: fixed value |
| alexa 把灯调到七 | `set_light(room='hall', on=False, brightness=7)` | `set_light(room=..., on=True, brightness=7)` | made up something that was not said |
| 把我的灯向下调到低亮度 | `set_light(room=..., on=False, brightness=0)` | `set_light(room=..., on=True)` | wrong value: true or false |
| 调暗灯 | `set_light(room=..., on=False)` | `set_light(room=..., on=True)` | wrong value: true or false |
| 协调所有流行歌曲类别 | `add_to_shopping_list(items=['流行歌曲类别'])` | `no_call` | called a function although none fits |
| 列一份关于张学友演唱会时间表的清单 | `add_to_shopping_list(items=['张学友演唱会时间表'])` | `no_call` | called a function although none fits |
| 帮我开始创建我的厨房清单 | `add_to_shopping_list(items=['厨房'])` | `no_call` | called a function although none fits |
| 将联系人添加到联系人清单 | `add_to_shopping_list(items=...)` | `no_call` | called a function although none fits |
| 你能把我的咖啡机设置为早上七点给我煮咖啡吗 | `set_alarm(at='07:00')` | `no_call` | called a function although none fits |
| 我的咖啡冷了请多煮点咖啡 | `start_timer(minutes=...)` | `no_call` | called a function although none fits |

## home, written one by one: 12 of 86

| request | answer | right would be | mistake |
| --- | --- | --- | --- |
| 19.5 in the study would be nice | `set_alarm(at='19:50')` | `set_temperature(room='office', celsius=19.5)` | wrong function |
| pull all the blinds up | `set_blinds(room='everywhere', position='closed')` | `set_blinds(room='everywhere', position='open')` | wrong value: fixed value |
| draw the bedroom curtains | `set_blinds(room='bedroom', position=...)` | `set_blinds(room='bedroom', position='closed')` | asked for something that was said |
| can you play Hey Jude by the Beatles | `play(music='Hey Jude', volume=100)` | `play(music='Hey Jude by the Beatles')` | wrong value: text |
| ok that's enough music | `no_call` | `stop_music()` | called nothing |
| wake me at quarter to seven | `set_alarm(at='18:45')` | `set_alarm(at='06:45')` | wrong value: time |
| dim the light to 40 | `set_light(room=..., on=False, brightness=40)` | `set_light(room=..., on=True, brightness=40)` | wrong value: true or false |
| vacuum the living room | `set_light(room='living_room', on=False)` | `no_call` | called a function although none fits |
| turn on the TV in the living room | `set_light(room='living_room', on=True)` | `no_call` | called a function although none fits |
| delete the seven o'clock alarm | `set_alarm(at='19:00')` | `no_call` | called a function although none fits |
| 工作日早上七点半的闹钟 | `set_alarm(at='07:30', days=['monday'])` | `set_alarm(at='07:30', days=['monday', 'tuesday', 'wednesday', 'thursday', 'friday'])` | wrong value: list |
| 计时一刻钟 | `start_timer(minutes=1)` | `start_timer(minutes=15)` | wrong value: number |

## home, written by another prompt: 80 of 251

| request | answer | right would be | mistake |
| --- | --- | --- | --- |
| heating living room to 21 from 6:30 tomorrow | `set_temperature(room='living_room', celsius=21); set_alarm(at='06:30')` | `set_temperature(room='living_room', celsius=21)` | wrong number of calls |
| timer 12 min kitchen, bread in the toaster oven | `start_timer(minutes=12, label='kitchen'); start_timer(minutes=..., label='toaster oven')` | `start_timer(minutes=12)` | wrong number of calls |
| lights in bathroom 40% and heating to 23, im back at 7:20 | `set_light(room='bathroom', on=True, brightness=40); set_temperature(room='bathroom', celsius=23); set_alarm(at='19:20')` | `set_light(room='bathroom', on=True, brightness=40); set_temperature(room='bathroom', celsius=23)` | wrong number of calls |
| i wish my nights werent 12 hours long | `start_timer(minutes=12)` | `no_call` | called a function although none fits |
| kitchen lights on, radio on bbc 4 and alarm 5:45 weds | `set_light(room='kitchen', on=True); play(music='bbc 4'); set_alarm(at='17:45')` | `set_light(room='kitchen', on=True); play(music='bbc 4'); set_alarm(at='05:45', days=['wednesday'])` | wrong value: time |
| play rain playlist in bedroom at volume 20 and turn the alarm off | `play(music='rain playlist', volume=20); set_alarm(at='00:00')` | `play(music='rain playlist', volume=20)` | wrong number of calls |
| shopping: eggs, cheese, kitchen roll, and kitchen lights to 80% at 5pm | `add_to_shopping_list(items=['eggs', 'cheese', 'kitchen roll', 'kitchen lights']); set_alarm(at='17:00', days=['sunday']); set_alarm(at='17:00', days=['monday'])` | `add_to_shopping_list(items=['eggs', 'cheese', 'kitchen roll'])` | wrong number of calls |
| alarm 7:30 weekdays and office blinds up at 7:45 | `set_alarm(at='07:30', days=['monday', 'tuesday', 'wednesday', 'thursday', 'friday', 'saturday', 'sunday']); set_blinds(room='office', position='open')` | `set_alarm(at='07:30', days=['monday', 'tuesday', 'wednesday', 'thursday', 'friday'])` | wrong number of calls |
| Good morning, could you please switch on the kitchen lights at half past six this morning? | `set_light(room='kitchen', on=True, brightness=30)` | `set_light(room='kitchen', on=True)` | optional argument too many or too few |
| Would you be so kind as to close the living room blinds at sunset, which is around quarter past four at this time of year? | `set_blinds(room='living_room', position='closed'); set_blinds(room='living_room', position='half')` | `set_blinds(room='living_room', position='closed')` | wrong number of calls |
| I should like an alarm for quarter to seven tomorrow morning in the bedroom, please. | `set_alarm(at='07:45')` | `set_alarm(at='06:45')` | wrong value: time |
| Please dim the hall lights to fifty percent after ten o'clock at night. | `set_light(room='hall', on=False, brightness=50); set_alarm(at='22:00')` | `set_light(room='hall', on=True, brightness=50)` | wrong number of calls |
| Would you set the office heating to twenty-one degrees from nine until half past twelve on weekdays? | `set_temperature(room='office', celsius=21); set_temperature(room='office', celsius=9); set_temperature(room='office', celsius=12)` | `set_temperature(room='office', celsius=21)` | wrong number of calls |
| Could you play my morning playlist, the one called Gentle Start, in the kitchen? | `play(music='Gentle Start', volume=0); play(music='kitchen')` | `play(music='Gentle Start')` | wrong number of calls |
| Please close the bedroom blinds and set an alarm for seven o'clock on Saturday. | `set_blinds(room='bedroom', position='closed'); set_alarm(at='19:00', days=['saturday'])` | `set_blinds(room='bedroom', position='closed'); set_alarm(at='07:00', days=['saturday'])` | wrong value: time |
| add milk eggs and bread to the shopping list | `add_to_shopping_list(items=['milk eggs', 'bread'])` | `add_to_shopping_list(items=['milk', 'eggs', 'bread'])` | wrong value: list |
| play my workout playlist in the bathroom | `play(music='workout playlist', volume=100); set_light(room='bathroom', on=True)` | `play(music='workout playlist')` | wrong number of calls |
| close the living room blinds and dim the hall lights | `set_blinds(room='living_room', position='closed'); set_light(room='hall', on=False)` | `set_blinds(room='living_room', position='closed'); set_light(room='hall', on=True)` | wrong value: true or false |
| add oat milk to the shopping list and remove eggs | `add_to_shopping_list(items=['oat milk']); set_alarm(at=...)` | `add_to_shopping_list(items=['oat milk'])` | wrong number of calls |
| play some lofi in the office | `play(music='lofi', volume=50)` | `play(music='lofi')` | optional argument too many or too few |
| play jazz in the living room and set the lights to 40 percent | `play(music='jazz', volume=40); set_light(room='living_room', on=True, brightness=40)` | `play(music='jazz'); set_light(room='living_room', on=True, brightness=40)` | optional argument too many or too few |
| turn the bathroom lights to warm white and set a 15 minute timer | `set_light(room='bathroom', on=True, brightness=15); start_timer(minutes=15)` | `set_light(room='bathroom', on=True); start_timer(minutes=15)` | optional argument too many or too few |
| Can you set an alarm for Lena tomorrow morning? She has the dentist | `set_alarm(at='00:00', days=['monday'])` | `set_alarm(at=...)` | made up something that was not said |
| Add eggs, oat milk and nappies size 4 to the shopping list | `add_to_shopping_list(items=['eggs', 'oat milk', 'nappies', 'size 4'])` | `add_to_shopping_list(items=['eggs', 'oat milk', 'nappies size 4'])` | wrong value: list |
| Set the heating to 21 in the bathroom from 6:30 to 7:15 tomorrow, Mia has her bath then | `set_temperature(room='bathroom', celsius=21); set_alarm(at='06:30', days=['monday', 'tuesday', 'wednesday', 'thursday', 'friday', 'saturday', 'sunday'])` | `set_temperature(room='bathroom', celsius=21)` | wrong number of calls |
| Tom's alarm 6:45 weekdays and bedroom heating down to 17 please | `set_alarm(at='06:45', days=['monday', 'tuesday', 'wednesday', 'thursday', 'friday', 'saturday', 'sunday']); set_temperature(room='bedroom', celsius=17)` | `set_alarm(at='06:45', days=['monday', 'tuesday', 'wednesday', 'thursday', 'friday']); set_temperature(room='bedroom', celsius=17)` | wrong value: list |
| Bedroom blinds to 30%, rain sounds in the bedroom because Mia can't sleep, and dim the bedroom lights to 10% | `set_blinds(room='bedroom', position='half'); set_alarm(at='15:00', days=['monday', 'tuesday', 'wednesday', 'thursday', 'friday', 'saturday', 'sunday']); set_light(room='bedroom', on=False, brightness=10)` | `set_blinds(room='bedroom', position='half'); play(music='rain sounds'); set_light(room='bedroom', on=True, brightness=10)` | wrong function |
| Start a 25 minute timer in the office and set the office lights to 80% | `start_timer(minutes=25, label='25 minute'); set_light(room='office', on=True, brightness=80)` | `start_timer(minutes=25); set_light(room='office', on=True, brightness=80)` | optional argument too many or too few |
| Make the bathroom warmer before the kids have their bath | `no_call` | `set_temperature(room='bathroom', celsius=...)` | called nothing |
| Set Lena's alarm for 7:10 on school days and play the wake up playlist in the bedroom | `set_alarm(at='07:10', days=['sunday']); play(music='wake up playlist')` | `set_alarm(at='07:10', days=['monday', 'tuesday', 'wednesday', 'thursday', 'friday']); play(music='wake up playlist')` | wrong value: list |
| turn the living room lights down to like thirty percent and put some jazz on in there | `set_light(room='living_room', on=False, brightness=30); play(music='jazz')` | `set_light(room='living_room', on=True, brightness=30); play(music='jazz')` | wrong value: true or false |
| okay so Leo's coming at four thirty so dim the kitchen lights a bit and play something upbeat | `set_light(room='kitchen', on=False); play(music='upbeat')` | `set_light(room='kitchen', on=True); play(music='upbeat')` | wrong value: true or false |
| turn the bathroom heating on to twenty four at quarter past six and cancel my seven o'clock alarm | `set_temperature(room='bathroom', celsius=24); set_alarm(at='19:00')` | `set_temperature(room='bathroom', celsius=24)` | wrong number of calls |
| start a twenty minute timer in the bathroom and bump the bathroom heating up a bit | `start_timer(minutes=20, label='bathroom'); set_temperature(room='bathroom', celsius=...)` | `start_timer(minutes=20); set_temperature(room='bathroom', celsius=...)` | optional argument too many or too few |
| remove oat milk from the list and add candles and matches and put the bedroom lights on forty percent | `set_light(room='bedroom', on=True, brightness=40); add_to_shopping_list(items=['oat milk']); add_to_shopping_list(items=['candles', 'matches'])` | `add_to_shopping_list(items=['candles', 'matches']); set_light(room='bedroom', on=True, brightness=40)` | wrong number of calls |
| put the bedroom lights to warm white and set the bedroom heating to eighteen when I go to bed at ten thirty | `set_light(room='bedroom', on=True, brightness=100); set_temperature(room='bedroom', celsius=18)` | `set_light(room='bedroom', on=True); set_temperature(room='bedroom', celsius=18)` | optional argument too many or too few |
| Close the bedroom blinds at sunset, which is 16:52 today, do it yourself, don't ask me. | `set_blinds(room='bedroom', position='closed'); set_alarm(at='16:52')` | `set_blinds(room='bedroom', position='closed')` | wrong number of calls |
| Play the Rolling Stones in the office at a volume I can hear over the printer. | `play(music='Rolling Stones', volume=100)` | `play(music='Rolling Stones')` | optional argument too many or too few |
| Hall light off, then office heating down to 18 from 4 pm. | `set_light(room='hall', on=False); set_temperature(room='office', celsius=18); set_alarm(at='16:00')` | `set_light(room='hall', on=False); set_temperature(room='office', celsius=18)` | wrong number of calls |
| Turn off everything in the house except the fridge, I'm going to bed at 22:30. | `set_light(room='everywhere', on=False, brightness=0); set_alarm(at='22:30')` | `set_light(room='everywhere', on=False); stop_music()` | wrong function |
| Radio on in the bathroom, Radio 4, and a 25 minute timer for the bath. | `set_alarm(at='00:00', days=['saturday']); play(music='Radio 4'); start_timer(minutes=25, label='bathroom')` | `play(music='Radio 4'); start_timer(minutes=25)` | wrong number of calls |
| Office lights at 60 and the living room music off, I've got Pete on the call at 10. | `set_light(room='office', on=False); stop_music()` | `set_light(room='office', on=True, brightness=60); stop_music()` | wrong value: true or false |
| Living room lights at 40 percent and jazz on quietly, nobody talks over it. | `set_light(room='living_room', on=True, brightness=40); play(music='jazz', volume=0)` | `set_light(room='living_room', on=True, brightness=40); play(music='jazz')` | optional argument too many or too few |
| turn off all the lights except the hall, going to bed at half ten | `set_light(room='hall', on=False); set_alarm(at='10:30')` | `set_light(room='kitchen', on=False); set_light(room='living_room', on=False); set_light(room='bedroom', on=False); set_light(room='bathroom', on=False); set_light(room='office', on=False)` | wrong number of calls |
| play the radio in the bathroom at 7 for lily's shower, not too loud | `play(music='radio', volume=7)` | `play(music='radio')` | optional argument too many or too few |
| set an alarm for 5:45 in the bedroom, the dough has to go in by 6 | `set_alarm(at='05:45', days=['wednesday'])` | `set_alarm(at='05:45')` | optional argument too many or too few |
| open the kitchen blinds halfway, i want daylight on the counter | `set_blinds(room='kitchen', position='half'); set_blinds(room='kitchen', position='open')` | `set_blinds(room='kitchen', position='half')` | wrong number of calls |
| living room music, ella fitzgerald, 9pm sharp for lily's birthday, and hall light down to 20% | `play(music='living room music'); play(music='ella fitzgerald', volume=90); set_light(room='hall', on=False, brightness=20)` | `play(music='ella fitzgerald'); set_light(room='hall', on=True, brightness=20)` | wrong number of calls |
| kitchen heating to 20 from 5:30 tomorrow, its bake day | `set_temperature(room='kitchen', celsius=20); set_alarm(at='05:30')` | `set_temperature(room='kitchen', celsius=20)` | wrong number of calls |
| its freezing in the bedroom again | `no_call` | `set_temperature(room='bedroom', celsius=...)` | called nothing |
| can u turn the living room lights to like 30% when the film starts at 21:15 | `set_light(room='living_room', on=True, brightness=30); set_alarm(at='21:15')` | `set_light(room='living_room', on=True, brightness=30)` | wrong number of calls |
| wake me up at 6:40 tomorrow pls, the bus is at 7:05 | `set_alarm(at='06:40'); set_alarm(at='07:05')` | `set_alarm(at='06:40')` | wrong number of calls |
| play some lofi on the kitchen speaker and turn the hall light off | `play(music='lofi', volume=100); set_light(room='hall', on=False)` | `play(music='lofi'); set_light(room='hall', on=False)` | optional argument too many or too few |
| turn the heating up to 22 in the living room and down to 17 in the bedroom after 23:00 | `set_temperature(room='living_room', celsius=22); set_temperature(room='bedroom', celsius=17); set_alarm(at='23:00')` | `set_temperature(room='living_room', celsius=22)` | wrong number of calls |
| put the alarm on for 7:15 on weekdays and set a 25 min timer for the office, im doing homework | `set_alarm(at='07:15', days=['monday', 'tuesday', 'wednesday', 'thursday', 'friday', 'saturday', 'sunday']); start_timer(minutes=25, label='office')` | `set_alarm(at='07:15', days=['monday', 'tuesday', 'wednesday', 'thursday', 'friday']); start_timer(minutes=25)` | wrong value: list |
| make the bathroom warmer before my shower | `no_call` | `set_temperature(room='bathroom', celsius=...)` | called nothing |
| play blinding lights in the living room, then dim the lights to 40% at 22:30 | `play(music='blinding lights'); set_light(room='living_room', on=False, brightness=40); set_alarm(at='22:30')` | `play(music='blinding lights'); set_light(room='living_room', on=True, brightness=40)` | wrong number of calls |
| 小艾，把客厅的灯调到40%，我要开会了 | `set_light(room='living_room', on=False, brightness=40)` | `set_light(room='living_room', on=True, brightness=40)` | wrong value: true or false |
| 书房加热到22度，我十分钟后到 | `set_temperature(room='office', celsius=22); start_timer(minutes=10)` | `set_temperature(room='office', celsius=22)` | wrong number of calls |
| 百叶窗拉到一半，西晒太刺眼了 | `set_blinds(room='bathroom', position='half')` | `set_blinds(room=..., position='half')` | made up something that was not said |
| 帮我把卧室空调调到26度，睡前吹一小时就关 | `set_temperature(room='bedroom', celsius=26); start_timer(minutes=60)` | `set_temperature(room='bedroom', celsius=26)` | wrong number of calls |
| 放一下周杰伦的《晴天》，放在书房 | `play(music='晴天', volume=100); play(music='周杰伦', volume=100); play(music='周杰伦', volume=100); play(music='周杰伦', volume=100)` | `play(music='周杰伦的《晴天》')` | wrong number of calls |
| 你能不能帮我跟房东老陈说一下，把房租从四千二降到三千八 | `set_alarm(at='04:20', days=['thursday'])` | `no_call` | called a function although none fits |
| 客厅暖气开到24度，我十一点回家 | `set_temperature(room='living_room', celsius=24); set_alarm(at='23:00')` | `set_temperature(room='living_room', celsius=24)` | wrong number of calls |
| 早上6点40分叫我起床，闹钟名字叫上班 | `set_alarm(at='06:40', days=['monday', 'tuesday', 'wednesday', 'thursday', 'friday', 'saturday', 'sunday'])` | `set_alarm(at='06:40')` | optional argument too many or too few |
| 给我放点轻音乐，客厅音箱，音量小一点 | `play(music='轻音乐'); play(music='客厅音箱', volume=10)` | `play(music='轻音乐')` | wrong number of calls |
| 卧室灯调成暖黄色，然后把窗帘全部拉上 | `set_light(room='bedroom', on=True, brightness=25); set_blinds(room='everywhere', position='closed')` | `set_light(room='bedroom', on=True); set_blinds(room='bedroom', position='closed')` | wrong value: fixed value |
| 帮我给我孙子小明在十二月二十五号打个电话，祝他圣诞快乐。 | `set_alarm(at='12:55')` | `no_call` | called a function although none fits |
| 把购物清单里的牛奶删掉，家里已经有了，再加一盒豆腐。 | `no_call` | `add_to_shopping_list(items=['一盒豆腐'])` | called nothing |
| 把卧室的窗帘关上，下午太阳太晒了，床单要褪色。 | `set_blinds(room='bedroom', position='closed'); set_blinds(room='bedroom', position='closed')` | `set_blinds(room='bedroom', position='closed')` | wrong number of calls |
| 卧室的灯调暗一点，再把床头的音乐关掉，我准备睡觉了。 | `set_light(room='bedroom', on=False); stop_music()` | `set_light(room='bedroom', on=True); stop_music()` | wrong value: true or false |
| 放周杰伦的晴天 | `play(music='周杰伦')` | `play(music='周杰伦的晴天')` | wrong value: text |
| 厨房定时器15分钟 | `start_timer(minutes=15, label='厨房定时器')` | `start_timer(minutes=15)` | optional argument too many or too few |
| 书房灯亮一点 | `set_light(room='office', on=True, brightness=1)` | `set_light(room='office', on=True)` | optional argument too many or too few |
| 把厨房的灯调亮一点，再设个十分钟的定时器，汤要炖着 | `set_light(room='kitchen', on=True, brightness=10); start_timer(minutes=10)` | `set_light(room='kitchen', on=True); start_timer(minutes=10)` | optional argument too many or too few |
| 小宇他们在客厅玩，把客厅的音乐关小点，我听不见锅响 | `stop_music()` | `no_call` | called a function although none fits |
| 购物清单加上鸡蛋两盒大葱一把酱油一瓶 | `add_to_shopping_list(items=['鸡蛋', '两盒', '大葱', '酱油'])` | `add_to_shopping_list(items=['鸡蛋两盒', '大葱一把', '酱油一瓶'])` | wrong value: list |
| 把厨房定时器设成三十五分钟，烤鸡翅用的 | `start_timer(minutes=35); start_timer(minutes=..., label='烤鸡翅')` | `start_timer(minutes=35)` | wrong number of calls |
| 购物清单里牛奶划掉，再加一袋面粉 | `add_to_shopping_list(items=['牛奶']); add_to_shopping_list(items=['一袋面粉'])` | `add_to_shopping_list(items=['一袋面粉'])` | wrong number of calls |
| 把客厅的灯调成暖黄色，然后放一下周杰伦的歌 | `set_light(room='living_room', on=True, brightness=25); play(music='周杰伦')` | `set_light(room='living_room', on=True); play(music='周杰伦')` | optional argument too many or too few |

## git, written one by one: 16 of 84

| request | answer | right would be | mistake |
| --- | --- | --- | --- |
| anything uncommitted? | `no_call` | `status()` | called nothing |
| am I clean? | `no_call` | `status()` | called nothing |
| amend with message typo in docs | `commit(message='typo in docs')` | `commit(message='typo in docs', amend=True)` | optional argument too many or too few |
| overwrite what's on the remote with my version | `push(branch='overwrite')` | `push(force=True)` | optional argument too many or too few |
| pull but put my stuff on top | `pull()` | `pull(rebase=True)` | optional argument too many or too few |
| take me back to develop | `undo_commits()` | `switch(branch='develop')` | wrong function |
| what's different in package.json | `no_call` | `diff(file='package.json')` | called nothing |
| what exactly am I about to commit | `commit(message=...)` | `diff(staged=True)` | wrong function |
| oops, wrong branch, take back the last 3 commits but leave the files alone | `undo_commits(count=3, keep_changes=False)` | `undo_commits(count=3)` | optional argument too many or too few |
| kill the last commit and everything in it | `undo_commits(count=1); undo_commits()` | `undo_commits(keep_changes=False)` | wrong number of calls |
| wipe out the last two commits completely, I don't want those changes | `undo_commits(count=2)` | `undo_commits(count=2, keep_changes=False)` | optional argument too many or too few |
| open a pull request | `pull()` | `no_call` | called a function although none fits |
| clone https://github.com/psf/requests | `log(author='github.com/psf/requests')` | `no_call` | called a function although none fits |
| tag this as v2.0 | `commit(message='v2.0')` | `no_call` | called a function although none fits |
| stash this and go to main | `stash(action='save')` | `stash(action='save'); switch(branch='main')` | wrong number of calls |
| 从这里拉个新分支 feat/export | `pull()` | `switch(branch='feat/export', create=True)` | wrong function |

## git, written by another prompt: 73 of 252

| request | answer | right would be | mistake |
| --- | --- | --- | --- |
| 帮我切到小王昨天建的那个分支 | `switch(branch='小王昨天建的那个')` | `switch(branch=...)` | made up something that was not said |
| 帮我 diff 一下 feature/login-captcha 和 main，只看 src/api 目录 | `diff(file='feature/login-captcha', staged=True); diff(staged=True)` | `no_call` | called a function although none fits |
| 帮我 pull 一下远程 dev，昨晚11:40 小王好像推了东西上来 | `pull(rebase=True)` | `pull()` | optional argument too many or too few |
| README.md 我手滑改乱了，把这个文件的改动全丢掉吧 | `delete_branch(branch='README.md')` | `no_call` | called a function although none fits |
| 帮我看一下 src/pay/alipay.ts 的历史，是哪天被谁改的 | `log(author='src/pay/alipay.ts')` | `no_call` | called a function although none fits |
| new branch fix/login-redirect off main | `switch(branch='fix/login-redirect')` | `switch(branch='fix/login-redirect', create=True)` | optional argument too many or too few |
| stash only the web/ changes | `stash(action='list')` | `no_call` | called a function although none fits |
| history for src/auth/session.ts, last 10 | `log(count=10, author='src/auth/session.ts')` | `no_call` | called a function although none fits |
| diff HEAD~3 HEAD -- package.json | `diff(file='HEAD~3', staged=True); diff(file='package.json')` | `no_call` | called a function although none fits |
| show me what changed in a3f9e1c | `diff(file='a3f9e1c')` | `no_call` | called a function although none fits |
| delete the branch dani made last week | `delete_branch(branch='dani')` | `delete_branch(branch=...)` | made up something that was not said |
| can u open a PR for feature/invoice-export into main | `merge(branch='feature/invoice-export')` | `no_call` | called a function although none fits |
| tag v3.1.0 on that merge commit | `commit(message='tag v3.1.0')` | `no_call` | called a function although none fits |
| i was working on plot code, then got a call and forgot to commit. can u stash it and switch me back to main, ill get it later | `stash(action='save')` | `stash(action='save'); switch(branch='main')` | wrong number of calls |
| undo my last commit, the one from 2am, i committed the wrong train split file... keep my changes though | `undo_commits(count=1); commit(message=..., amend=True)` | `undo_commits(count=1, keep_changes=True)` | wrong number of calls |
| what did i change in model.py since yesterday at 5pm | `no_call` | `diff(file='model.py')` | called nothing |
| stash all my changes, i need to look at marta's branch for a sec | `stash(action='list'); log(author='marta')` | `stash(action='save')` | wrong number of calls |
| tag this as v1.0 before the client demo on the 28th | `commit(message='v1.0 before the client demo on the 28th')` | `no_call` | called a function although none fits |
| undo the last commit, i committed at 10:32 by accident with the 4 psd exports in it, keep the changes though | `undo_commits(count=1); commit(message='keep the changes though', amend=True)` | `undo_commits(count=1, keep_changes=True)` | wrong number of calls |
| whats staged right now? and unstage the exports/ folder please | `status(); stage(files=['exports/'])` | `status()` | wrong number of calls |
| 我好像把 config/db.json 改坏了 帮我看下 git status | `diff(file='config/db.json'); status()` | `status()` | wrong number of calls |
| 帮我看看 git log 最近 10 条 谁在 feature/login-fix 上提交的 | `log(count=10, author='feature/login-fix')` | `log(count=10)` | optional argument too many or too few |
| 把 feature/cart 合到 main 如果有冲突告诉我是哪几个文件 | `status()` | `switch(branch='main'); merge(branch='feature/cart')` | wrong number of calls |
| utils/date.js 第 40 行附近 diff 一下 看看改了啥 | `diff(file='utils/date.js', staged=True)` | `diff(file='utils/date.js')` | optional argument too many or too few |
| 推到 origin main 之前先告诉我本地领先 origin 几个 commit | `log(count=3); log(count=1)` | `no_call` | called a function although none fits |
| 现在是凌晨2点17分 我快疯了 能不能把 utils/date.js 恢复成上一次提交的样子 | `undo_commits(count=1)` | `no_call` | called a function although none fits |
| 我 pull 的时候说 Your local changes would be overwritten 怎么办 我不想丢我那 3 个文件的改动 | `undo_commits(count=3, keep_changes=True)` | `no_call` | called a function although none fits |
| 帮我 pull origin dev 一下 然后再切回 feature/order-v2 | `pull(rebase=True); switch(branch='feature/order-v2')` | `pull(); switch(branch='feature/order-v2')` | optional argument too many or too few |
| 能不能帮我打一个 v2.4.0 的 tag 然后推上去 | `push(branch='v2.4.0')` | `no_call` | called a function although none fits |
| 帮我开个 PR 到 main 标题就写 fix payment timeout | `commit(message='fix payment timeout')` | `no_call` | called a function although none fits |
| 帮我把 origin 上的 feature/cart-old 删掉 本地的也删 | `delete_branch(branch='origin'); delete_branch(branch='feature/cart-old')` | `delete_branch(branch='feature/cart-old')` | wrong number of calls |
| 把 feature/cart 的最后 2 个 commit 看一下 message 写的什么 顺便 show 一下 a3f9c21 的 diff | `log(count=2, author='feature/cart'); diff(file='a3f9c21')` | `log(count=2)` | wrong number of calls |
| show me the last 10 commits on main with author names, i need them for standup at 9:30 | `log(count=10, author='main')` | `log(count=10)` | optional argument too many or too few |
| unstage src/config/prod.env, i added it by accident | `stage(files=['src/config/prod.env'])` | `no_call` | called a function although none fits |
| pull origin main into my branch and tell me if there are conflicts | `pull(rebase=True)` | `pull()` | optional argument too many or too few |
| list all branches sorted by last commit date, i want to see which ones are stale | `log(); status()` | `no_call` | called a function although none fits |
| merge feature/search-v2 into develop, use --no-ff please | `merge(branch='feature/search-v2'); commit(message='use --no-ff')` | `switch(branch='develop'); merge(branch='feature/search-v2')` | wrong function |
| stash everything, i need to check something on main, then pop it back | `stage(); stash(action='pop')` | `stash(action='save'); switch(branch='main'); stash(action='pop')` | wrong number of calls |
| diff main..feature/checkout-ui, just the stat summary, not the full patch | `diff(file='main..feature/checkout-ui', staged=True)` | `no_call` | called a function although none fits |
| what did Ravi push since monday 2026-12-21 09:00? | `no_call` | `log(author='Ravi')` | called nothing |
| stash my changes and call it wip-retry-logic | `stash(action='save'); stash(action='list')` | `stash(action='save')` | wrong number of calls |
| tag this as v2.4.0 and push the tag | `push(branch='v2.4.0')` | `no_call` | called a function although none fits |
| can you show me what exactly changed in utils.js compared to yesterday's version around 6pm | `no_call` | `diff(file='utils.js')` | called nothing |
| put the new images folder into the next save | `stage(files=['new images'])` | `stage(files=['images'])` | wrong value: list |
| stash everything i have right now, i need to look at something else for a sec | `stage()` | `stash(action='save')` | wrong function |
| can you make a pull request for my dark mode work so Dana can look at it | `pull()` | `no_call` | called a function although none fits |
| 我刚 commit 写了个 fix bug 太丑了，能不能改成 fix: 修复退款金额为负数的问题 然后再提一次 | `commit(message='fix: 修复退款金额为负数的问题', amend=True); commit(message=...)` | `commit(message='fix: 修复退款金额为负数的问题', amend=True)` | wrong number of calls |
| 把 src/main/java/com/xx/order/OrderController.java 和 OrderMapper.xml 加到暂存区，application-dev.yml 先别动 | `stage(files=['src/main/java/com/xx/order/OrderController.java', 'OrderMapper.xml', 'application-dev.yml'])` | `stage(files=['src/main/java/com/xx/order/OrderController.java', 'OrderMapper.xml'])` | wrong value: list |
| 我要去开 3 点的会，先把手头的东西 stash 一下，stash 名叫 wip-redis-cache | `stash(action='save'); stash(action='list')` | `stash(action='save')` | wrong number of calls |
| 从 develop 切一个新分支 hotfix/pay-timeout-1224 然后切过去 | `switch(branch='develop', create=True)` | `switch(branch='hotfix/pay-timeout-1224', create=True)` | wrong value: text |
| 对比一下 feature/order-refund 和 develop 的差异，主要想看 OrderService.java 那里 | `diff(file='feature/order-refund'); diff(file='develop'); diff(file='OrderService.java')` | `no_call` | called a function although none fits |
| 你能不能帮我提个 PR 给王浩 review 一下，我的改动在 feature/order-refund-0312 | `commit(message='王浩 review 一下'); diff(file='feature/order-refund-0312')` | `no_call` | called a function although none fits |
| 把 payment-gateway 目录下今天的 diff 给我看看，我改了 PayService.java 和 RefundHandler.java | `diff(file='payment-gateway'); diff(file='PayService.java', staged=True); diff(file='RefundHandler.java')` | `diff(file='payment-gateway')` | wrong number of calls |
| 帮我跑一下 mvn test，看看 OrderServiceTest 过没过 | `log(author='mvn test'); log(author='OrderServiceTest')` | `no_call` | called a function although none fits |
| 把 wip-redis-cache 那个 stash apply 回来，然后 drop 掉 | `stash(action='pop'); stash(action='drop')` | `stash(action='pop')` | wrong number of calls |
| 帮我 commit 一下 userservice 目录，commit 信息随便写一个就行 | `commit(message='userservice')` | `stage(files=['userservice']); commit(message=...)` | wrong number of calls |
| 把 src/order/retry.go 加到暂存区，别带 go.sum | `stage(files=['src/order/retry.go', 'go.sum'])` | `stage(files=['src/order/retry.go'])` | wrong value: list |
| push 到 origin feat/order-retry | `push(branch='origin feat/order-retry')` | `push(branch='feat/order-retry')` | wrong value: text |
| feat/order-retry 合进 dev，用 --no-ff | `merge(branch='feat/order-retry'); switch(branch='dev', create=True)` | `switch(branch='dev'); merge(branch='feat/order-retry')` | optional argument too many or too few |
| src/pay/refund.ts 跟 a3f9c12 比一下 diff | `diff(file='src/pay/refund.ts', staged=True); diff(file='a3f9c12')` | `no_call` | called a function although none fits |
| 先 stash，我去看下 14:30 那个线上告警 | `stash(action='list')` | `stash(action='save')` | wrong value: fixed value |
| 列一下本地分支，看哪些已经合进 main 了 | `status()` | `no_call` | called a function although none fits |
| README.md 的改动撤了，别动别的 | `undo_commits(count=1)` | `no_call` | called a function although none fits |
| utils/hash.ts 最近三次提交的改动给我看 | `log(count=3, author='utils/hash.ts')` | `no_call` | called a function although none fits |
| 打个 v2.4.1 的 tag 推上去 | `push(branch='v2.4.1')` | `no_call` | called a function although none fits |
| 我先把手上的改动存一下，我要临时去修 bug，stash 一下 | `stash(action='save'); stash(action='save')` | `stash(action='save')` | wrong number of calls |
| 远程的 dev 分支有没有新东西？先帮我取一下，不用合并 | `pull()` | `no_call` | called a function although none fits |
| 帮我开一个 pull request 给 main，标题就写 新版会员页，然后请小王 review 一下 | `pull(rebase=True); pull(rebase=False)` | `no_call` | called a function although none fits |
| 把 Button.tsx 和 Modal.tsx 分两次提交，第一个 message 写 fix: 按钮 hover 颜色 | `commit(message='fix: 按钮 hover 颜色'); commit(message='Modal.tsx')` | `stage(files=['Button.tsx']); commit(message='fix: 按钮 hover 颜色'); stage(files=['Modal.tsx']); commit(message=...)` | wrong number of calls |
| 昨晚十一点那个 commit 的 diff 给我看一下，我想确认改了啥 | `commit(message=...)` | `no_call` | called a function although none fits |
| 你能不能把 stash 里那个 wip 弹出来，看看 useCart.ts 还在不在 | `stash(action='list'); diff(file='useCart.ts')` | `stash(action='pop')` | wrong number of calls |
| 拉一下 origin/main 的最新代码，我 pull 一直报 non-fast-forward | `pull(rebase=True)` | `pull()` | optional argument too many or too few |
| 看下 feat/login 比 main 多了几个提交，哪些是我 12月3号做的 | `log(count=12, author='feat/login')` | `no_call` | called a function although none fits |

## support, written one by one: 4 of 78

| request | answer | right would be | mistake |
| --- | --- | --- | --- |
| has A-77310 shipped yet | `refund_status(refund='A-77310')` | `track_order(order='A-77310')` | wrong function |
| A-70925: you sent me a red scarf, I ordered a blue one. returning it | `return_item(order='A-70925', item='red scarf', reason='changed_mind')` | `return_item(order='A-70925', item='red scarf', reason='wrong_item')` | wrong value: fixed value |
| I don't like the sunglasses after all, can I give them back? A-33004 | `return_item(order='A-33004', item='sunglasses')` | `return_item(order='A-33004', item='sunglasses', reason='changed_mind')` | optional argument too many or too few |
| track A-66301 and send me its invoice | `send_invoice(order='A-66301')` | `track_order(order='A-66301'); send_invoice(order='A-66301')` | wrong number of calls |

## support, written by another prompt: 60 of 252

| request | answer | right would be | mistake |
| --- | --- | --- | --- |
| Can I return the navy dress from A-10417? It doesnt fit at the hips. Please send me the return label. | `return_item(order='A-10417', item='navy dress', reason='too_big')` | `return_item(order='A-10417', item='navy dress', reason='too_small')` | wrong value: fixed value |
| I wish you still had the grey coat in size S, can you bring it back in stock? | `return_item(order=..., item='grey coat', reason='too_small')` | `no_call` | called a function although none fits |
| I forgot my password, can you send me a reset link? It's 22:45 and I cannot log in. | `reset_password(email='22:45')` | `reset_password(email=...)` | made up something that was not said |
| Dear friends, I believe a parcel from you has gone missing. It was meant to come on Thursday the 12th, around noon, to 14 Mill Lane, and nobody has received it. Please search for it, the reference is A-10387. | `track_order(order='A-10387')` | `report_missing_parcel(order='A-10387')` | wrong function |
| Dear sirs, I sent back the blue scarf from order A-10198 on the 2nd, and I should like to know the status of my refund, reference R-5521, as it has not reached my bank account yet. | `return_item(order='A-10198', item='blue scarf'); refund_status(refund='R-5521')` | `refund_status(refund='R-5521')` | wrong number of calls |
| Hello, could you tell me when order A-10322 will be sent out, and whether I can still exchange the cardigan for a medium at the same time? | `track_order(order='A-10322'); exchange_item(order=..., item='cardigan', size='M')` | `track_order(order='A-10322'); exchange_item(order='A-10322', item='cardigan', size='M')` | asked for something that was said |
| hey sofia here order A-10293 says shipped on monday but no update since can u track it pls | `report_missing_parcel(order='A-10293')` | `track_order(order='A-10293')` | wrong function |
| hi my bank changed so i need the billing address on A-18844 to be 8 elm street london SE1 7QD | `change_billing_address(address='A-18844')` | `change_billing_address(address='8 elm street london SE1 7QD')` | wrong value: text |
| can i swap the jeans on A-12095 for a size 30 instead of 32 they are too big on me | `exchange_item(order='A-12095', item='jeans', size='S')` | `exchange_item(order='A-12095', item='jeans', size=...)` | made up something that was not said |
| please change the billing address on order A-10355 to ul. Lipowa 14/3, 30-120 Krakow, the old one is from my ex's flat, i dont live there since october | `change_billing_address(address='A-10355'); change_billing_address(address='Lipowa 14/3, 30-120 Krakow')` | `change_billing_address(address='ul. Lipowa 14/3, 30-120 Krakow')` | wrong number of calls |
| order A-10390 for tomek's birthday, the black jacket and the watch, please cancel it, i ordered it sunday 22 nov at 22:30 | `cancel_order(order='A-10390'); cancel_order(order='sunday 22 nov')` | `cancel_order(order='A-10390')` | wrong number of calls |
| can you pause my tea subscription until january? i have too many presents to open and dont want the box every month, next one is on 15 dec i think | `pause_subscription(months=1); change_delivery_day(order=..., day='12-15')` | `pause_subscription(months=1)` | wrong number of calls |
| can you swap the jeans on A-10301 from L to M? i ordered them on 2 dec and they are too big. my name is Hannah Clarke | `exchange_item(order='A-10301', item='jeans', size='L'); change_shipping_address(order='Hannah Clarke', address=...)` | `exchange_item(order='A-10301', item='jeans', size='M')` | wrong number of calls |
| my voucher code SPRING15 doesnt work at checkout for order A-10340 on 16 dec, please add it to my account | `redeem_voucher(code='SPRING15'); redeem_voucher(code='A-10340')` | `redeem_voucher(code='SPRING15')` | wrong number of calls |
| Hi, can you track order A-10293 for me? Customer Lena Brandt says it still hasn't come, she ordered on 3 Nov and I need to tell her today. | `track_order(order='A-10293'); change_delivery_day(order='3 Nov', day='+0')` | `track_order(order='A-10293')` | wrong number of calls |
| Can you check on A-10455 and A-10456 both? Dundee customers, one says dispatched 9 Dec and nothing since. | `track_order(order='A-10455'); report_missing_parcel(order='A-10456')` | `track_order(order='A-10455'); track_order(order='A-10456')` | wrong function |
| Can you send me invoices for all orders in November as PDF? A-10300 to A-10340 is fine, accountant wants them by Friday. | `send_invoice(order='A-10340')` | `send_invoice(order=...)` | made up something that was not said |
| Hi, I have voucher code WINTER15 from the newsletter. Can I use it on A-10700 which I'm placing tomorrow or only next time? | `redeem_voucher(code='WINTER15'); redeem_voucher(code='A-10700')` | `no_call` | called a function although none fits |
| Hello, I can't log in since yesterday morning, I tried three times and it says wrong password. My name is Ahmet Yilmaz, could you send me a reset link? Thanks! | `reset_password(email='Ahmet Yilmaz')` | `reset_password(email=...)` | made up something that was not said |
| Hi, could you send me an invoice for order A-10301? My work needs it for the expense report, the accountant Mrs Verhoeven asked for it on Monday morning. | `send_invoice(order='A-10301'); send_invoice(order='Mrs Verhoeven')` | `send_invoice(order='A-10301')` | wrong number of calls |
| The bank sent me a letter, my billing address is still the old flat on Elm Street 7. Can you update the billing address on order A-10333 to 22 Greenway Close? Same postcode area as before, I checked on the map. | `change_billing_address(address='22 Greenway Close'); change_billing_address(address='Elm Street 7')` | `change_billing_address(address='22 Greenway Close')` | wrong number of calls |
| I changed my work email last week after I started at the new job in Hamburg. Can you change the email on my account from the old one to the new one? My name is Lena Brandt, the account is under my name. | `change_email(new_email='Lena Brandt')` | `change_email(new_email=...)` | made up something that was not said |
| Hi, I bought two pairs of trainers by accident at 11:30 at night on Sunday 6 December, size 42 and size 43. Can you cancel the size 43 one, order A-10690? The 42 fits perfectly. | `cancel_order(order='A-10690'); exchange_item(order='42', item='trainers', size='S')` | `cancel_order(order='A-10690')` | wrong number of calls |
| The last two socks boxes had two pairs of size 39 when I ordered size 43 both times, so I'm done. Please end my subscription from today, Wednesday 16 December. Thank you. | `cancel_subscription(); change_delivery_day(order=..., day='wednesday')` | `cancel_subscription()` | wrong number of calls |
| quiero cambiar la talla de una chaqueta que compré, me queda grande, ¿cómo lo hago? | `exchange_item(order=..., item='chaqueta', size='L')` | `exchange_item(order=..., item='chaqueta', size=...)` | made up something that was not said |
| oye me acabo de mudar a Bilbao (calle Ercilla 27, 4º izq, 48009) y quiero que la dirección de envío de A-10520 sea esta, ¿se puede? | `change_shipping_address(order='A-10520', address='Bilbao (calle Ercilla 27, 4º izq, 48009')` | `change_shipping_address(order='A-10520', address='calle Ercilla 27, 4º izq, 48009')` | wrong value: text |
| pausa la suscripción de calcetines durante enero, me voy a Málaga del 5 al 20 de enero | `pause_subscription(months=1); change_delivery_day(order=..., day='01-20')` | `pause_subscription(months=1)` | wrong number of calls |
| quiero devolver la sudadera de A-10355 y que me devuelvan el dinero, ya la mandé el 9 de diciembre | `return_item(order='A-10355', item='sudadera'); refund_status(refund=...)` | `return_item(order='A-10355', item='sudadera')` | wrong number of calls |
| también cambia la dirección de facturación a la misma de Bilbao porfa, que la tarjeta es la del banco nuevo | `no_call` | `change_billing_address(address=...)` | called nothing |
| la chaqueta de lana de A-10441 la quiero en L no en M, me queda pequeña, ¿me cambiáis? | `exchange_item(order='A-10441', item='chaqueta de lana', size='S')` | `exchange_item(order='A-10441', item='chaqueta de lana', size='L')` | wrong value: fixed value |
| 你好 我12月2号下的单 A-10293 怎么还显示待发货 我急着穿啊 | `report_missing_parcel(order='A-10293')` | `track_order(order='A-10293')` | wrong function |
| 我12月9号晚上7点50在小区门口拿的快递 系统说已签收 可我到现在没找到包裹 你们帮我查查在哪 | `report_missing_parcel(order='12月9')` | `report_missing_parcel(order=...)` | made up something that was not said |
| 这单要开发票 抬头北京星云科技有限公司 税号我晚点发你 | `send_invoice(order=..., email='北京星云科技有限公司')` | `send_invoice(order=...)` | optional argument too many or too few |
| 上次那个R-5521的退款到账了没有 退都三天了 银行卡尾号8821 | `refund_status(refund='R-5521'); refund_status(refund='8821')` | `refund_status(refund='R-5521')` | wrong number of calls |
| 我有张优惠券 码是WINTER25 帮我兑换一下 满300能用吗 | `redeem_voucher(code='WINTER25'); redeem_voucher(code='300')` | `redeem_voucher(code='WINTER25')` | wrong number of calls |
| 账号密码忘了 手机号还是尾号3381 能帮我重置一下吗 今晚想登 | `reset_password(email='3381')` | `reset_password(email=...)` | made up something that was not said |
| 上次那个单子帮我改到明天下午送 我要在家等 不用改地址 | `no_call` | `change_delivery_day(order=..., day='+1')` | called nothing |
| 那件衣服买大了 帮我换小一码吧 订单号我忘了 | `exchange_item(order=..., item=..., size='S')` | `exchange_item(order=..., item='衣服', size=...)` | asked for something that was said |
| 我的账单地址搬家后变了 麻烦帮我把A-10102的付款账单地址改成杭州市西湖区文三路398号 | `change_billing_address(address='杭州市西湖区文三路398号'); change_billing_address(address='A-10102')` | `change_billing_address(address='杭州市西湖区文三路398号')` | wrong number of calls |
| 我之前退的衣服退款还没到账 能帮我查一下吗 我12月10号寄回去的 | `refund_status(refund='12月10')` | `refund_status(refund=...)` | made up something that was not said |
| 那个每月一件基础款T恤的订阅能不能暂停两个月 12月到明年2月先不扣款 谢谢 | `pause_subscription(months=2); pause_subscription(months=12)` | `pause_subscription(months=2)` | wrong number of calls |
| 我不想再订阅了 帮我把订阅直接结束掉吧 账号是陈思琪的 | `cancel_subscription(); cancel_subscription(); cancel_subscription()` | `cancel_subscription()` | wrong number of calls |
| 我一米六二 一百零五斤 你觉得我穿M还是L好看一点啊 | `exchange_item(order=..., item='我穿M', size='L')` | `no_call` | called a function although none fits |
| 系统显示A-10388 12月3号下午两点十分就签收了 可是我家门口根本没有包裹 能帮我查查快递到哪了吗 | `track_order(order='A-10388')` | `report_missing_parcel(order='A-10388')` | wrong function |
| 麻烦把A-10457的发票发到我邮箱 公司报销要用 抬头写上海小鹿贸易有限公司 | `send_invoice(order='A-10457', email='上海小鹿贸易有限公司')` | `send_invoice(order='A-10457')` | optional argument too many or too few |
| 我上次退的那件羽绒服 R-5521 查一下钱到账了没 我12月5号就寄回去了 | `refund_status(refund='R-5521'); return_item(order='12月5', item='羽绒服')` | `refund_status(refund='R-5521')` | wrong number of calls |
| A-10310那条牛仔裤不合适 我想退回去 怎么操作 | `return_item(order='A-10310', item='牛仔裤', reason='too_small')` | `return_item(order='A-10310', item='牛仔裤')` | optional argument too many or too few |
| 王磊 我的包裹显示昨天下午五点签收了 我根本没收到 帮我查一下 | `report_missing_parcel(order='王磊')` | `report_missing_parcel(order=...)` | made up something that was not said |
| 收货地址改成浦东新区张杨路1200号10栋 收件人李建国 | `change_shipping_address(order=..., address='浦东新区张杨路1200号10栋'); change_shipping_address(order=..., address='李建国')` | `change_shipping_address(order=..., address='浦东新区张杨路1200号10栋')` | wrong number of calls |
| 退货A-10122那件黑色毛衣 尺码大了 换成L码 不用退钱 | `return_item(order='A-10122', item='黑色毛衣', reason='too_big')` | `exchange_item(order='A-10122', item='黑色毛衣', size='L')` | wrong function |
| 我的月度订阅暂停两个月 明年一月五号开始 | `pause_subscription(months=2); change_delivery_day(order=..., day='2021-01-05')` | `pause_subscription(months=2)` | wrong number of calls |
| 上周三下午三点下的单 A-10350 还没发货吗 | `refund_status(refund='A-10350')` | `track_order(order='A-10350')` | wrong function |
| 12月28号晚上八点多下的单，单号A-10308，今天下午三点了还没到，你帮我查查 | `change_delivery_day(order='A-10308', day='12-28')` | `track_order(order='A-10308')` | wrong function |
| 那件外套A-10330太大了，能不能换一个小一号的，M换成S | `exchange_item(order='A-10330', item='外套', size='M')` | `exchange_item(order='A-10330', item='外套', size='S')` | wrong value: fixed value |
| 上个礼拜退的衣服，退货单号R-5521，钱怎么还没退到我卡里啊，你看一下 | `return_item(order='R-5521', item='衣服')` | `refund_status(refund='R-5521')` | wrong function |
| A-10315那个东西，星期五我要去医院，能不能改成星期六上午送 | `change_delivery_day(order='A-10315', day='tuesday')` | `change_delivery_day(order='A-10315', day='saturday')` | wrong value: date |
| 张建国说要开个发票，订单A-10340，抬头写张建国，帮我开一下好吗 | `send_invoice(order='A-10340', email='张建国')` | `send_invoice(order='A-10340')` | optional argument too many or too few |
| 我密码忘了，登不上去，怎么重新设置啊，手机号是138开头的那个 | `reset_password(email='138')` | `reset_password(email=...)` | made up something that was not said |
| 快递显示昨天就签收了，我根本没收到，你帮我查一下A-10362包裹到哪里去了 | `track_order(order='A-10362')` | `report_missing_parcel(order='A-10362')` | wrong function |
| 那个定期送的袜子我不想订了，1月5号以后就别再寄了，直接结束吧 | `cancel_order(order='1月5')` | `cancel_subscription()` | wrong function |
