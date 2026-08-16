from app.agent.tool.mock_data import ORDERS


def query_order(order_id:str) -> dict:
    """根据订单号查询订单情况,包括状态、商品、金额、物流信息。"""
    order = ORDERS.get(order_id)
    if not order:
        return {"success":False,"error":f"未找到订单{order_id},请核实订单号"}
    return {"success":True,"order":order}