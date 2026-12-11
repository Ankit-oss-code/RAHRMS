import streamlit as st
from engine import DOCS, Search, database, personal

st.set_page_config(page_title='HRAG | Employee desk', page_icon='📘')
st.caption('HRAG   /   EMPLOYEE SELF-SERVICE      •      RESEARCH DEMO')
st.title('Employee desk')
st.caption('Fictional records only  ·  Snapshot at 31 December 2026')

@st.cache_resource
def index(dense):
    return Search(dense)

db = database()
actor = st.sidebar.selectbox('Simulate an employee', [r[0] for r in db.execute('SELECT id FROM staff ORDER BY id')], index=4)
st.sidebar.info('Anyone can switch demo identities. Use synthetic data only.')
row = db.execute('SELECT * FROM staff WHERE id=?',(actor,)).fetchone()
a,b = st.tabs(['Policy search','My annual leave'])
with a:
    query = st.text_input('What would you like to check?',placeholder='How many days can I work from home?')
    mode = st.radio('Search method',['BM25','Vector','Hybrid'],horizontal=True)
    if query.strip():
        try:
            matches = index(mode!='BM25').rank(query,mode)
        except (OSError, ImportError, RuntimeError, ValueError):
            st.warning('Local embedding model unavailable. Select BM25 or see README.md.')
            matches = None
        if matches == []:
            st.info('No matching clause found. Contact HR for guidance.')
        elif matches:
            st.caption('Matching policy excerpts · Check that the clause covers your question.')
            for key in matches[:3]:
                title, section, clause = DOCS[key]
                with st.container(border=True):
                    st.markdown(f'**{title}**')
                    st.write(clause)
                    st.caption(f'{key}  /  {section}  ·  v1  ·  Effective 1 January 2026')
with b:
    st.subheader('How many days can I carry forward?')
    st.caption(f"{actor}  ·  {row['department']}  ·  Confirmation date {row['confirmed_on']}")
    st.info(personal(db,actor,actor))
    st.write(DOCS['LV'][2])
    st.caption('LV  /  Carry-forward  ·  v1  ·  Effective 1 January 2026')
db.close()
