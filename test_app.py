from streamlit.testing.v1 import AppTest
from pathlib import Path

app = AppTest.from_file(str(Path(__file__).with_name('app.py')),default_timeout=45).run()
assert not app.exception
assert any(x.value.startswith('4 days.') for x in app.info)
app.selectbox[0].select('E004').run()
assert any(x.value.startswith('0 days.') for x in app.info)
app.selectbox[0].select('E010').run()
assert any('Balance missing' in x.value for x in app.info)
app.text_input[0].input('How many days can I work from home?').run()
assert any('WF  /' in x.value for x in app.caption)
app.text_input[0].input('xyzzy').run()
assert any('No matching' in x.value for x in app.info)
assert not app.exception
print('Streamlit checks passed')
