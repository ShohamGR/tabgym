from tabgym.datasets.all_datasets import OpenMLDatasetID, TabularDatasetID

# TabArena: A Living Benchmark for Machine Learning on Tabular Data
# https://openreview.net/forum?id=jZqCqpCLdU
# https://www.openml.org/search?type=study&study_type=task&id=457
TABARENA = [
            # These three TabArena datasets have no OpenMLDatasetID member.
            # OpenMLDatasetID.BIN_ANONYM_APS_FAILURE,
            # OpenMLDatasetID.BIN_ANONYM_BIORESPONSE,
            # OpenMLDatasetID.BIN_ANONYM_KDDCUP_09_APPETENCY,
            OpenMLDatasetID.BIN_COMPUTERS_JM1_CODE_DEFECTIONS,
            OpenMLDatasetID.BIN_COMPUTERS_MALWARE_ANDROID_NATICUSDROID,
            OpenMLDatasetID.BIN_CONSUMER_CHURN_TELEPHONY,
            OpenMLDatasetID.BIN_CONSUMER_ECOMMERCE_SHIPPING_DATA,
            OpenMLDatasetID.BIN_CONSUMER_MARKETING_CAMPAIGN,
            OpenMLDatasetID.BIN_CONSUMER_ONLINE_SHOPPERS_PURCHASE_INTENTION,
            OpenMLDatasetID.BIN_FINANCIAL_BANK_CUSTOMER_CHURN_SHRUTIME,
            OpenMLDatasetID.BIN_FINANCIAL_BANK_MARKETING,
            OpenMLDatasetID.BIN_FINANCIAL_BANKRUPTCY_POLISH_COMPANIES,
            OpenMLDatasetID.BIN_FINANCIAL_BANKRUPTCY_PREDICTION_TAIWANESE,
            OpenMLDatasetID.BIN_FINANCIAL_CC_TAIWAN_CREDIT_DEFAULT,
            OpenMLDatasetID.BIN_FINANCIAL_CREDIT_FICO_HELOC,
            OpenMLDatasetID.BIN_FINANCIAL_CREDIT_GERMAN,
            OpenMLDatasetID.BIN_FINANCIAL_CREDIT_GIVE_ME_SOME,
            OpenMLDatasetID.BIN_FINANCIAL_CREDIT_IS_THIS_A_GOOD_CUSTOMER,
            OpenMLDatasetID.BIN_FINANCIAL_INSURANCE_MOBILE_HOME_POLICY_COIL200,
            OpenMLDatasetID.BIN_HEALTHCARE_BLOOD_TRANSFUSION,
            OpenMLDatasetID.BIN_HEALTHCARE_DIABETES_RISK_FACTORS,
            OpenMLDatasetID.BIN_HEALTHCARE_DIABETES_US130,
            OpenMLDatasetID.BIN_NATURE_SEISMIC_BUMPS,
            OpenMLDatasetID.BIN_PROFESSIONAL_AMAZON_EMPLOYEE_ACCESS,
            OpenMLDatasetID.BIN_PROFESSIONAL_HR_ANALYTICS_JOB_CHANGE_DATA_SCIENTISTS,
            OpenMLDatasetID.BIN_SCIENCE_MICROWAVE_HAZELNUT_SPREAD_CONTAMINANT_DETECTION,
            OpenMLDatasetID.BIN_SCIENCE_QSAR_BIODEG,
            OpenMLDatasetID.BIN_SPORTS_FITNESS_CLUB_GYM_ATTENDANCE,
            OpenMLDatasetID.BIN_TRANSPORTATION_CUSTOMER_SATISFACTION_AIRLINES,
            OpenMLDatasetID.BIN_TRANSPORTATION_VEHICLE_COUPON_RECOMMENDATION,
            OpenMLDatasetID.MUL_COMPUTERS_PHISHING_WEBSITE_HUDDERSFIELD,
            OpenMLDatasetID.MUL_GENETICS_SPLICE_DNA,
            OpenMLDatasetID.MUL_HEALTHCARE_MATERNAL_HEALTH_RISK,
            OpenMLDatasetID.MUL_HEALTHCARE_MIC_MYOCARDIAL_INFARCTION,
            OpenMLDatasetID.MUL_PROFESSIONAL_STUDENTS_DROPOUT_AND_ACADEMIC_SUCCESS,
            OpenMLDatasetID.MUL_NATURE_SPACE_STELLAR_SDSS17,
            OpenMLDatasetID.MUL_SCIENCE_ANNEAL_CHEMICAL,
            OpenMLDatasetID.MUL_SCIENCE_HIV_QSAR,
            OpenMLDatasetID.REG_CONSUMER_DIAMONDS_PRICES,
            OpenMLDatasetID.REG_FINANCIAL_INSURANCE_PREMIUM_DATA,
            OpenMLDatasetID.REG_FOOD_DELIVERY_TIME,
            OpenMLDatasetID.REG_FOOD_WINE_QUALITY,
            OpenMLDatasetID.REG_HOUSES_CALIFORNIA_HOUSES,
            OpenMLDatasetID.REG_HOUSES_MIAMI,
            OpenMLDatasetID.REG_NATURE_FISH_TOXICITY,
            OpenMLDatasetID.REG_SCIENCE_AIRFOIL_SELF_NOISE,
            OpenMLDatasetID.REG_SCIENCE_CONCRETE_COMPRESSIVE_STRENGTH,
            OpenMLDatasetID.REG_SCIENCE_PHYSIOCHEMICAL_PROTEIN,
            OpenMLDatasetID.REG_SCIENCE_QSAR_TID_11,
            OpenMLDatasetID.REG_SCIENCE_SUPERCONDUCTIVITY,
            OpenMLDatasetID.REG_TRANSPORTATION_USED_FIAT_500_PRICES,
            ]

# All datasets with > 10K, < 150K examples
TABARENA_BIG = [
    OpenMLDatasetID.BIN_FINANCIAL_CREDIT_FICO_HELOC,
    OpenMLDatasetID.BIN_COMPUTERS_JM1_CODE_DEFECTIONS,
    OpenMLDatasetID.BIN_CONSUMER_ECOMMERCE_SHIPPING_DATA,
    OpenMLDatasetID.BIN_CONSUMER_ONLINE_SHOPPERS_PURCHASE_INTENTION,
    OpenMLDatasetID.BIN_TRANSPORTATION_VEHICLE_COUPON_RECOMMENDATION,
    OpenMLDatasetID.REG_HOUSES_MIAMI,
    OpenMLDatasetID.BIN_PROFESSIONAL_HR_ANALYTICS_JOB_CHANGE_DATA_SCIENTISTS,
    OpenMLDatasetID.REG_HOUSES_CALIFORNIA_HOUSES,
    OpenMLDatasetID.REG_SCIENCE_SUPERCONDUCTIVITY,
    OpenMLDatasetID.BIN_FINANCIAL_CC_TAIWAN_CREDIT_DEFAULT,
    OpenMLDatasetID.BIN_PROFESSIONAL_AMAZON_EMPLOYEE_ACCESS,
    OpenMLDatasetID.BIN_FINANCIAL_BANK_MARKETING,
    OpenMLDatasetID.REG_FOOD_DELIVERY_TIME,
    OpenMLDatasetID.REG_SCIENCE_PHYSIOCHEMICAL_PROTEIN,
    # BIN_ANONYM_KDDCUP_09_APPETENCY missing from enum (see TABARENA above).
    # OpenMLDatasetID.BIN_ANONYM_KDDCUP_09_APPETENCY,
    OpenMLDatasetID.REG_CONSUMER_DIAMONDS_PRICES,
    OpenMLDatasetID.BIN_HEALTHCARE_DIABETES_US130,
    # OpenMLDatasetID.BIN_ANONYM_APS_FAILURE,
    OpenMLDatasetID.MUL_NATURE_SPACE_STELLAR_SDSS17,
    OpenMLDatasetID.BIN_TRANSPORTATION_CUSTOMER_SATISFACTION_AIRLINES,
    OpenMLDatasetID.BIN_FINANCIAL_CREDIT_GIVE_ME_SOME,
]

# Too Big Datasets
# OpenMLDatasetID.BIN_ANONYM_BIORESPONSE (1776 Features)
# OpenMLDatasetID.MUL_SCIENCE_HIV_QSAR (1617 Features)
# OpenMLDatasetID.BIN_ANONYM_KDDCUP_09_APPETENCY (212 Features)
def is_tabarena_invalid_for_model(model_name: str, dataset_id: TabularDatasetID) -> bool:
    # Keep benchmark dataset discovery independent of optional baseline packages.
    from tabgym.baselines.tabicl import TabICL

    # TabICL can't handle datasets with very many features. The original skip list
    # also held BIN_ANONYM_BIORESPONSE and BIN_ANONYM_KDDCUP_09_APPETENCY, but those
    # were removed from OpenMLDatasetID ("Get rid of ANONYM datasets"); only
    # MUL_SCIENCE_HIV_QSAR (1617 features) remains in the enum.
    if model_name == TabICL.SHORT_NAME and dataset_id in [OpenMLDatasetID.MUL_SCIENCE_HIV_QSAR]:
        print(f"🤯 Skipping {dataset_id.name} for {model_name} as it has too many features.")
        return True
    return False # To do: think which datasets are invalid for LLM baseline
