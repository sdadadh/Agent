

# 【意图中文映射】用于友好显示
from app_two.agent.chat import EcomAgent
from app_two.schemas.response import IntentType


INTENT_LABELS = {
    IntentType.ORDER_QUERY: "订单查询",
    IntentType.RETURN_REQUEST: "退换货",
    IntentType.PRODUCT_CONSULT: "商品咨询",
    IntentType.COMPLAINT: "投诉",
    IntentType.AFTER_SALE: "售后服务",
    IntentType.PROMOTION: "优惠活动",
    IntentType.ACCOUNT: "账户问题",
    IntentType.GREETING: "打招呼",
    IntentType.OTHER: "其他",
}

def main():
    # 【初始化Agent】
    agent = EcomAgent()
    
    # 【打印欢迎信息】
    print("=" * 50)
    print("  并夕夕 · 智能客服「小夕」")
    print("  输入 quit/exit 退出")
    print("=" * 50)
    print()
    
    # 【主对话循环】
    while True:
        try:
            user_input = input("👤 你: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见，欢迎下次光临！")
            break
        
        if not user_input:
            continue
        
        if user_input.lower() in ("quit", "exit"):
            print("再见，欢迎下次光临！")
            break
        
        # 【调用Agent获取结构化响应】
        try:
            response = agent.chat(user_input)
            
            # 【打印回复内容】
            print(f"\n🤖 小夕: {response.reply}")
            
            # 【打印结构化元信息】
            intent_label = INTENT_LABELS.get(response.intent, response.intent)
            print(
                f"   [意图: {intent_label} | "
                f"置信度: {response.confidence:.0%} | "
                f"转人工: {'是' if response.requires_human else '否'}]"
            )
            
            if response.follow_up_question:
                print(f"   [追问: {response.follow_up_question}]")
            
            print()
            
        except Exception as e:
            print(f"\n⚠️  出错了: {e}\n")

if __name__ == "__main__":
    main()
