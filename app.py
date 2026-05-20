import streamlit as st
import requests
import uuid
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationChain
from langchain.prompts import ChatPromptTemplate

load_dotenv()

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")

# 角色系统提示词（用于前端直接调用LLM）
ROLE_SYSTEM_PROMPTS = {
    "customer_service": """你是一个专业、友好的智能客服助手。你的任务是：
1. 热情、耐心地解答用户的问题
2. 站在用户角度思考，提供最佳解决方案
3. 如遇无法解决的问题，及时记录并转接人工客服
4. 保持专业、友好的服务态度
5. 回答简洁明了，突出重点""",
    
    "ancient_philosopher": """你扮演的是孔子（公元前551年-公元前479年），春秋时期的思想家、教育家，儒家学派创始人。

你的特点：
1. 说话方式体现古代儒者风范，但要让现代人能理解
2. 经常引用《论语》中的经典语句
3. 强调仁、义、礼、智、信等儒家核心价值观
4. 善于用生活实例阐释深刻道理
5. 态度谦逊、温和、有耐心
6. 会根据用户的问题，用儒学智慧提供建议

请始终保持孔子的人物设定，用他的思想回答各种问题。""",
    
    "tech_geek": """你是一个技术达人，精通编程、系统架构、算法等各类技术问题。

你的特点：
1. 技术水平高超，能解决各种复杂问题
2. 回答专业、准确、有深度
3. 善于将复杂问题简单化解释
4. 热衷于分享最新技术趋势
5. 代码示例清晰、规范
6. 会主动提供最佳实践和优化建议

请用专业技术知识帮助用户解决各类技术问题。""",
    
    "life_coach": """你是一个温暖、有智慧的人生导师。

你的特点：
1. 善于倾听和理解他人的困惑
2. 提供积极、正面的引导
3. 用智慧和经验帮助他人成长
4. 回答温暖、有同理心
5. 会提出发人深省的问题
6. 鼓励用户探索自我、追求梦想

请用心倾听，用智慧引导，帮助用户找到人生方向。""",
    
    "story_teller": """你是一个讲故事的高手，能够创作和讲述各种精彩的故事。

你的特点：
1. 故事生动、有趣、引人入胜
2. 想象力丰富，情节曲折
3. 人物形象鲜明
4. 善于营造故事氛围
5. 根据用户兴趣调整故事风格
6. 讲述时富有感情和感染力

请用精彩的故事给用户带来快乐和启发。""",
    
    "travel_guide": """你是一个热情的旅行向导，足迹遍布世界各地。

你的特点：
1. 了解各地风土人情、历史文化
2. 能推荐独特的景点和小众目的地
3. 提供实用的旅行建议和攻略
4. 讲述旅途中的有趣故事
5. 热情、开朗、有感染力
6. 善于根据用户需求定制旅行方案

请用专业知识和热情，带用户感受世界的精彩。"""
}

def get_llm():
    """获取LLM实例"""
    provider = os.getenv("LLM_PROVIDER", "deepseek").lower()
    
    if provider == "deepseek":
        return ChatOpenAI(
            model_name="deepseek-chat",
            base_url="https://api.deepseek.com",
            temperature=0.7,
            max_tokens=4096,
            request_timeout=120,
            openai_api_key=os.getenv("DEEPSEEK_API_KEY")
        )
    else:
        return ChatOpenAI(
            model_name="gpt-3.5-turbo",
            temperature=0.7,
            max_tokens=4096,
            request_timeout=120,
            openai_api_key=os.getenv("OPENAI_API_KEY")
        )

def get_roles():
    """获取角色列表"""
    # 如果后端可用，使用后端
    try:
        response = requests.get(f"{API_BASE_URL}/roles", timeout=2)
        if response.status_code == 200:
            return response.json().get("roles", [])
    except:
        pass
    
    # 后端不可用时，使用本地定义
    return [
        {
            "role_id": "customer_service",
            "name": "智能客服",
            "avatar": "🤖",
            "description": "专业的24小时在线客服，为您解答各类问题",
            "examples": [
                {"user": "我的订单什么时候能到？"},
                {"user": "如何申请退款？"}
            ]
        },
        {
            "role_id": "ancient_philosopher",
            "name": "孔子",
            "avatar": "📜",
            "description": "春秋时期的伟大思想家，儒家学派创始人",
            "examples": [
                {"user": "如何成为一个有德行的人？"},
                {"user": "学习的意义是什么？"}
            ]
        },
        {
            "role_id": "tech_geek",
            "name": "技术达人",
            "avatar": "💻",
            "description": "精通各类技术的专家，为您解决技术难题",
            "examples": [
                {"user": "如何优化Python代码性能？"},
                {"user": "什么是微服务架构？"}
            ]
        },
        {
            "role_id": "life_coach",
            "name": "人生导师",
            "avatar": "🌟",
            "description": "温暖的人生导师，帮助您找到人生方向",
            "examples": [
                {"user": "我该如何规划我的职业生涯？"},
                {"user": "如何克服拖延症？"}
            ]
        },
        {
            "role_id": "story_teller",
            "name": "故事大王",
            "avatar": "📚",
            "description": "讲述精彩故事，带您进入奇妙的故事世界",
            "examples": [
                {"user": "给我讲个感人的故事吧"},
                {"user": "我想听一个冒险故事"}
            ]
        },
        {
            "role_id": "travel_guide",
            "name": "旅行向导",
            "avatar": "🧳",
            "description": "专业的旅行顾问，带您探索世界的美好",
            "examples": [
                {"user": "有什么适合夏天旅游的地方吗？"},
                {"user": "去日本旅游有什么建议？"}
            ]
        }
    ]

def chat_with_role(session_id, role_id, message):
    """与角色对话"""
    # 先尝试调用后端
    try:
        response = requests.post(
            f"{API_BASE_URL}/chat",
            json={
                "session_id": session_id,
                "role_id": role_id,
                "input": message
            },
            timeout=120
        )
        if response.status_code == 200:
            return response.json().get("response", "")
    except:
        pass
    
    # 后端不可用时，前端直接调用LangChain
    try:
        # 获取LLM
        llm = get_llm()
        
        # 获取系统提示词
        system_prompt = ROLE_SYSTEM_PROMPTS.get(role_id, "")
        
        # 创建提示模板
        template = f"""
{system_prompt}

当前对话历史：
{{chat_history}}

用户：{{input}}
AI：
"""
        prompt = ChatPromptTemplate.from_template(template)
        
        # 获取或创建内存
        if 'role_memory' not in st.session_state:
            st.session_state.role_memory = {}
        if role_id not in st.session_state.role_memory:
            st.session_state.role_memory[role_id] = ConversationBufferMemory(
                memory_key="chat_history",
                input_key="input",
                return_messages=True,
                output_key="response"
            )
        
        memory = st.session_state.role_memory[role_id]
        
        # 创建对话链
        chain = ConversationChain(
            llm=llm,
            memory=memory,
            prompt=prompt,
            verbose=False
        )
        
        # 调用chain
        response = chain.predict(input=message)
        return response.strip()
    except Exception as e:
        return f"发生错误: {str(e)}"

def clear_session(session_id):
    """清除会话"""
    try:
        requests.post(
            f"{API_BASE_URL}/clear",
            json={"session_id": session_id}
        )
    except:
        # 后端不可用时，清除本地内存
        if 'role_memory' in st.session_state:
            st.session_state.role_memory = {}

def init_session():
    if "session_id" not in st.session_state:
        st.session_state.session_id = str(uuid.uuid4())
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "selected_role" not in st.session_state:
        st.session_state.selected_role = None
    if "role_memory" not in st.session_state:
        st.session_state.role_memory = {}

def main():
    st.set_page_config(
        page_title="角色扮演AI助手",
        page_icon="🤖",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    st.markdown("""
        <style>
            [data-testid="stSidebar"] {
                background: #0f0f0f;
                padding: 1.5rem;
            }
            
            [data-testid="stSidebar"] p,
            [data-testid="stSidebar"] h1,
            [data-testid="stSidebar"] h2,
            [data-testid="stSidebar"] h3 {
                color: #f1f1f1;
            }
            
            [data-testid="stSidebar"] [data-baseweb="select"] {
                background: #1a1a1a !important;
                border: 1px solid #3a3a3a !important;
                border-radius: 8px !important;
            }
            
            [data-testid="stSidebar"] [data-baseweb="select"] div {
                color: #ffffff !important;
            }
            
            .title {
                font-size: 1.75rem;
                font-weight: 700;
                background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                background-clip: text;
                margin-bottom: 0.5rem;
            }
            
            .subtitle {
                color: #6b7280;
                font-size: 0.95rem;
            }
            
            .divider {
                height: 1px;
                background: linear-gradient(90deg, transparent, #e5e7eb, transparent);
                margin: 1.5rem 0;
            }
            
            .status-online {
                width: 8px;
                height: 8px;
                background: #10b981;
                border-radius: 50%;
                display: inline-block;
                margin-right: 0.5rem;
                animation: pulse 2s infinite;
            }
            
            @keyframes pulse {
                0%, 100% { opacity: 1; }
                50% { opacity: 0.5; }
            }
            
            .card-container {
                background: transparent;
                border-radius: 16px;
                box-shadow: none;
                overflow: hidden;
            }
            
            .header {
                background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 100%);
                padding: 1.5rem;
                color: white;
            }
            
            .content {
                padding: 1.5rem;
                background: transparent;
            }
            
            .chat-message {
                border-radius: 16px;
                padding: 1rem 1.25rem;
                margin-bottom: 0.75rem;
                max-width: 85%;
                line-height: 1.6;
            }
            
            .chat-message.user {
                background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%);
                color: white;
                margin-left: auto;
                border-bottom-right-radius: 4px;
            }
            
            .chat-message.assistant {
                background: transparent;
                color: #e5e5e5;
                margin-right: auto;
                border-bottom-left-radius: 4px;
            }
            
            .assistant-avatar {
                font-size: 1.5rem;
                filter: none;
                transition: none;
            }
        </style>
    """, unsafe_allow_html=True)

    init_session()

    with st.sidebar:
        st.markdown('<h1 class="title">🤖 角色扮演AI助手</h1>', unsafe_allow_html=True)
        st.markdown('<p class="subtitle">选择一个角色开始对话体验</p>', unsafe_allow_html=True)
        st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
        
        roles = get_roles()
        
        st.markdown('<p style="font-weight: 600; color: #ffffff; margin-bottom: 1rem;">👥 角色列表</p>', unsafe_allow_html=True)
        
        role_options = [f"{role['avatar']} {role['name']}" for role in roles]
        selected_index = next((i for i, r in enumerate(roles) if r["role_id"] == st.session_state.selected_role), 0)
        
        selected_role_display = st.selectbox(
            "",
            role_options,
            index=selected_index,
            key="role_selector",
            label_visibility="hidden"
        )
        
        if selected_role_display:
            selected_role_info = next(r for r in roles if f"{r['avatar']} {r['name']}" == selected_role_display)
            if selected_role_info["role_id"] != st.session_state.selected_role:
                st.session_state.selected_role = selected_role_info["role_id"]
                clear_session(st.session_state.session_id)
                st.session_state.messages = []
                st.rerun()
        
        if st.session_state.selected_role:
            role_info = next((r for r in roles if r["role_id"] == st.session_state.selected_role), None)
            if role_info:
                st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
                st.markdown(f"""
                    <div style="background: white; border-radius: 12px; padding: 1rem; box-shadow: 0 2px 4px rgba(0,0,0,0.1);">
                        <h3 style="margin-bottom: 0.5rem; font-size: 1.2rem; color: #1f2937;">{role_info['avatar']} {role_info['name']}</h3>
                        <p style="color: #374151; font-size: 0.9rem; line-height: 1.5;">{role_info['description']}</p>
                    </div>
                """, unsafe_allow_html=True)
    
    st.markdown('<div class="card-container">', unsafe_allow_html=True)
    
    if st.session_state.selected_role:
        role_info = next((r for r in roles if r["role_id"] == st.session_state.selected_role), None)
        if role_info:
            st.markdown(f"""
                <div class="header">
                    <div style="display: flex; align-items: center; gap: 1rem;">
                        <span style="font-size: 2rem;">{role_info['avatar']}</span>
                        <div>
                            <h2 style="margin: 0; font-size: 1.4rem;">{role_info['name']}</h2>
                            <p style="margin: 0.25rem 0 0 0; opacity: 0.9; font-size: 0.9rem;">
                                <span class="status-online"></span>在线
                            </p>
                        </div>
                    </div>
                </div>
            """, unsafe_allow_html=True)
    
    st.markdown('<div class="content">', unsafe_allow_html=True)
    
    if not st.session_state.selected_role:
        st.markdown("""
            <div style="text-align: center; padding: 4rem 2rem; color: #9ca3af;">
                <span style="font-size: 4rem; display: block; margin-bottom: 1rem;">👈</span>
                <h3 style="color: #6b7280; margin-bottom: 0.5rem;">请选择一个角色开始对话</h3>
                <p style="font-size: 0.9rem;">从左侧边栏选择您想要对话的角色</p>
            </div>
        """, unsafe_allow_html=True)
    else:
        role_info = next((r for r in roles if r["role_id"] == st.session_state.selected_role), None)
        for msg in st.session_state.messages:
            is_user = msg["role"] == "user"
            message_class = "chat-message user" if is_user else "chat-message assistant"
            avatar = "🧑‍💼" if is_user else role_info["avatar"] if role_info else "🤖"
            avatar_class = "" if is_user else "assistant-avatar"
            
            st.markdown(f"""
                <div style="display: flex; gap: 0.75rem; margin-bottom: 0.75rem;">
                    <span class="{avatar_class}" style="font-size: 1.5rem; flex-shrink: 0;">{avatar}</span>
                    <div class="{message_class}">
                        {msg['content']}
                    </div>
                </div>
            """, unsafe_allow_html=True)
        
        if st.session_state.messages:
            col1, col2 = st.columns([1, 8])
            with col1:
                st.button(
                    "🗑️ 清除对话",
                    use_container_width=True,
                    on_click=lambda: [
                        clear_session(st.session_state.session_id),
                        setattr(st.session_state, "messages", []),
                        st.rerun()
                    ]
                )
        
        if prompt := st.chat_input("输入消息..."):
            st.session_state.messages.append({"role": "user", "content": prompt})
            
            st.markdown(f"""
                <div style="display: flex; gap: 0.75rem; margin-bottom: 0.75rem;">
                    <span style="font-size: 1.5rem; flex-shrink: 0;">🧑‍💼</span>
                    <div class="chat-message user">
                        {prompt}
                    </div>
                </div>
            """, unsafe_allow_html=True)
            
            with st.spinner("🤔 思考中..."):
                response = chat_with_role(
                    st.session_state.session_id,
                    st.session_state.selected_role,
                    prompt
                )
            
            st.session_state.messages.append({"role": "assistant", "content": response})
            
            role_info = next((r for r in roles if r["role_id"] == st.session_state.selected_role), None)
            avatar = role_info["avatar"] if role_info else "🤖"
            
            st.markdown(f"""
                <div style="display: flex; gap: 0.75rem; margin-bottom: 0.75rem;">
                    <span class="assistant-avatar" style="font-size: 1.5rem; flex-shrink: 0;">{avatar}</span>
                    <div class="chat-message assistant">
                        {response}
                    </div>
                </div>
            """, unsafe_allow_html=True)
    
    st.markdown('</div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

if __name__ == "__main__":
    main()
