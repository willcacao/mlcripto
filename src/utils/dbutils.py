import mysql.connector
from mysql.connector import pooling
import logging

# Configuração para dados locais (equivalente ao isLocal = true no Node.js)
DB_CONFIG = {
    'host': 'localhost',
    'user': 'root',
    'password': 'root',
    'database': 'bolsa',
    'port': 8889,
    'pool_name': 'mypool',
    'pool_size': 10,
    'pool_reset_session': True
}

# Configurar logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Pool de conexões
try:
    connection_pool = mysql.connector.pooling.MySQLConnectionPool(**DB_CONFIG)
    logger.info("Pool de conexões MySQL criado com sucesso!")
except mysql.connector.Error as err:
    logger.error(f"Erro ao criar pool de conexões: {err}")
    connection_pool = None

def execute_sql(sql, params=None):
    """
    Função para executar queries SQL
    
    Args:
        sql (str): Query SQL a ser executada
        params (tuple/list, optional): Parâmetros para a query
    
    Returns:
        list: Resultado da query
    """
    if params is None:
        params = []
    
    connection = None
    cursor = None
    
    try:
        # Obter conexão do pool
        connection = connection_pool.get_connection()
        cursor = connection.cursor(dictionary=True)
        
        # Executar query
        cursor.execute(sql, params)
        
        # Se for SELECT, retornar resultados
        if sql.strip().upper().startswith('SELECT'):
            rows = cursor.fetchall()
            return rows
        else:
            # Para INSERT, UPDATE, DELETE
            connection.commit()
            return cursor.rowcount
            
    except mysql.connector.Error as error:
        logger.error(f'Erro ao executar query: {error}')
        if connection:
            connection.rollback()
        raise error
    finally:
        if cursor:
            cursor.close()
        if connection:
            connection.close()

def test_connection():
    """
    Função para testar a conexão com o banco de dados
    
    Returns:
        bool: True se a conexão foi bem-sucedida, False caso contrário
    """
    try:
        connection = connection_pool.get_connection()
        if connection.is_connected():
            logger.info('Conexão com o banco de dados estabelecida com sucesso!')
            connection.close()
            return True
    except mysql.connector.Error as error:
        logger.error(f'Erro ao conectar com o banco de dados: {error}')
        return False
    
    return False

def get_pool():
    """
    Retorna o pool de conexões para uso avançado
    
    Returns:
        MySQLConnectionPool: Pool de conexões
    """
    return connection_pool
